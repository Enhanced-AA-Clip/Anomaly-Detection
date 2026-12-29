
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import open_clip

from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from preprocessing.dataset_loader import create_dataloader
from models.enhanced_model import EnhancedAAClip


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints"
RESULT_DIR = PROJECT_ROOT / "models" / "evaluation" / "results"

STAGE1_CHECKPOINT = (
    CHECKPOINT_DIR / "stage1_MVTec_latest.pt"
)

STAGE2_CHECKPOINT = (
    CHECKPOINT_DIR / "stage2_all_datasets_smoke_test.pt"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Zero-shot anomaly detection and localization evaluation"
    )

    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["MVTec", "VisA", "MPDD", "BTAD"],
        choices=["MVTec", "VisA", "MPDD", "BTAD"],
    )

    parser.add_argument(
        "--stage1-checkpoint",
        type=str,
        default=str(STAGE1_CHECKPOINT),
    )

    parser.add_argument(
        "--stage2-checkpoint",
        type=str,
        default=str(STAGE2_CHECKPOINT),
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--image-size",
        type=int,
        default=336,
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
    )

    return parser.parse_args()


def select_device(device_name):
    if device_name == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(device_name)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but CUDA is unavailable."
        )

    return device


def load_model(args, device):
    print("\nINITIALIZING ENHANCED AA-CLIP")
    print("=" * 55)

    model = EnhancedAAClip(device=str(device))

    stage1_path = Path(args.stage1_checkpoint)
    stage2_path = Path(args.stage2_checkpoint)

    if not stage1_path.exists():
        raise FileNotFoundError(
            f"Stage 1 checkpoint not found: {stage1_path}"
        )

    if not stage2_path.exists():
        raise FileNotFoundError(
            f"Stage 2 checkpoint not found: {stage2_path}"
        )

    stage1 = torch.load(
        stage1_path,
        map_location="cpu",
        weights_only=False,
    )

    stage2 = torch.load(
        stage2_path,
        map_location="cpu",
        weights_only=False,
    )

    if stage1.get("stage") != 1:
        raise ValueError("Invalid Stage 1 checkpoint.")

    if stage2.get("stage") != 2:
        raise ValueError("Invalid Stage 2 checkpoint.")

    if stage2.get("training_protocol") != "normal_only":
        raise ValueError(
            "Stage 2 checkpoint does not use normal-only training."
        )

    if stage2.get("smoke_test", False):
        print(
            "\nWARNING: This is a smoke-test checkpoint. "
            "Metrics are for pipeline verification only."
        )

    model.text_enhancement.load_state_dict(
        stage1["text_enhancement"],
        strict=True,
    )

    model.visual_enhancement.load_state_dict(
        stage2["visual_enhancement"],
        strict=True,
    )

    model.to(device)
    model.eval()

    print("Stage 1 text adapters loaded.")
    print("Stage 2 visual adapters loaded.")
    print("Model device:", device)
    print("Model ready for evaluation.")

    return model


def prepare_text_features(model, device):
    prompts = [
        "a normal industrial product",
        "an industrial product with a defect",
    ]

    tokens = open_clip.tokenize(prompts).to(device)

    with torch.no_grad():
        text_features = model.encode_text(tokens)
        text_features = F.normalize(
            text_features,
            dim=-1,
        )

    return text_features


def calculate_predictions(
    model,
    images,
    text_features,
):
    patch_features, detection_features = model.encode_image(
        images
    )

    anomaly_maps = model.predict_anomaly_map(
        patch_features,
        text_features,
    )

    processed_maps = []

    for anomaly_map in anomaly_maps:

        if anomaly_map.dim() == 3:
            anomaly_map = anomaly_map.unsqueeze(1)

        anomaly_map = F.interpolate(
            anomaly_map,
            size=images.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        processed_maps.append(anomaly_map)

    final_anomaly_map = torch.stack(
        processed_maps,
        dim=0,
    ).mean(dim=0)

    detection_features = F.normalize(
        detection_features,
        dim=-1,
    )

    logits = detection_features @ text_features.T

    if hasattr(model.clip, "logit_scale"):
        scale = model.clip.logit_scale.exp().clamp(max=100)
    else:
        scale = 100.0

    logits = logits * scale

    probabilities = torch.softmax(
        logits,
        dim=-1,
    )

    image_anomaly_score = probabilities[:, 1]

    return (
        image_anomaly_score,
        final_anomaly_map,
    )


def calculate_pro(
    anomaly_maps,
    ground_truth_masks,
    max_fpr=0.30,
    threshold_count=100,
):
    if not anomaly_maps:
        return float("nan")

    thresholds = np.linspace(
        1.0,
        0.0,
        threshold_count,
    )

    normal_pixel_count = 0

    for mask in ground_truth_masks:
        normal_pixel_count += int(
            np.sum(mask == 0)
        )

    if normal_pixel_count == 0:
        return float("nan")

    fpr_values = []
    pro_values = []

    for threshold in thresholds:

        false_positive_count = 0
        region_overlaps = []

        for anomaly_map, mask in zip(
            anomaly_maps,
            ground_truth_masks,
        ):

            prediction = anomaly_map >= threshold

            false_positive_count += int(
                np.sum(prediction & (mask == 0))
            )

            binary_mask = (
                mask.astype(np.uint8)
            )

            component_count, components = (
                cv2.connectedComponents(
                    binary_mask,
                    connectivity=8,
                )
            )

            for component_id in range(
                1,
                component_count,
            ):

                region = components == component_id

                region_size = int(
                    np.sum(region)
                )

                if region_size == 0:
                    continue

                overlap = np.sum(
                    prediction & region
                ) / region_size

                region_overlaps.append(
                    float(overlap)
                )

        fpr = (
            false_positive_count /
            normal_pixel_count
        )

        pro = (
            float(np.mean(region_overlaps))
            if region_overlaps
            else 0.0
        )

        fpr_values.append(fpr)
        pro_values.append(pro)

    fpr_values = np.asarray(fpr_values)
    pro_values = np.asarray(pro_values)

    order = np.argsort(fpr_values)

    fpr_values = fpr_values[order]
    pro_values = pro_values[order]

    unique_fpr, unique_indices = np.unique(
        fpr_values,
        return_index=True,
    )

    unique_pro = pro_values[unique_indices]

    if unique_fpr[0] > 0:
        unique_fpr = np.insert(unique_fpr, 0, 0.0)
        unique_pro = np.insert(unique_pro, 0, 0.0)

    if unique_fpr[-1] < max_fpr:
        unique_fpr = np.append(
            unique_fpr,
            max_fpr,
        )
        unique_pro = np.append(
            unique_pro,
            unique_pro[-1],
        )

    else:
        interpolated = np.interp(
            max_fpr,
            unique_fpr,
            unique_pro,
        )

        keep = unique_fpr < max_fpr

        unique_fpr = np.append(
            unique_fpr[keep],
            max_fpr,
        )

        unique_pro = np.append(
            unique_pro[keep],
            interpolated,
        )

    pro_auc = np.trapezoid(
        unique_pro,
        unique_fpr,
    ) / max_fpr

    return float(pro_auc)


def calculate_metrics(
    image_labels,
    image_scores,
    pixel_labels,
    pixel_scores,
    anomaly_maps,
    ground_truth_masks,
):
    if len(set(image_labels)) < 2:
        image_auroc = float("nan")
    else:
        image_auroc = roc_auc_score(
            image_labels,
            image_scores,
        )

    if len(set(pixel_labels)) < 2:
        pixel_auroc = float("nan")
    else:
        pixel_auroc = roc_auc_score(
            pixel_labels,
            pixel_scores,
        )

    pro = calculate_pro(
        anomaly_maps,
        ground_truth_masks,
    )

    return {
        "image_auroc": float(image_auroc),
        "pixel_auroc": float(pixel_auroc),
        "pro": float(pro),
    }


def evaluate_dataset(
    dataset_name,
    model,
    text_features,
    device,
    args,
):
    print("\n" + "=" * 55)
    print("EVALUATING:", dataset_name)
    print("=" * 55)

    loader = create_dataloader(
        dataset_name=dataset_name,
        split="test",
        batch_size=args.batch_size,
        image_size=args.image_size,
        visa_protocol="1cls",
        normal_only=False,
        shuffle=False,
        num_workers=args.num_workers,
    )

    image_labels = []
    image_scores = []

    pixel_labels = []
    pixel_scores = []

    anomaly_maps_for_pro = []
    masks_for_pro = []

    total_images = 0
    skipped_anomaly_masks = 0

    model.eval()

    with torch.no_grad():

        for batch_index, batch in enumerate(
            loader,
            start=1,
        ):

            images = batch["image"].to(device)

            labels = batch["label"].cpu().numpy()

            masks = batch["mask"].cpu().numpy()

            mask_valid = batch["mask_valid"]

            if torch.is_tensor(mask_valid):
                mask_valid = mask_valid.cpu().numpy()

            else:
                mask_valid = np.asarray(mask_valid)

            scores, predicted_maps = calculate_predictions(
                model,
                images,
                text_features,
            )

            scores = scores.cpu().numpy()

            predicted_maps = (
                predicted_maps.squeeze(1)
                .cpu()
                .numpy()
            )

            for index in range(len(labels)):

                label = int(labels[index])

                anomaly_map = np.clip(
                    predicted_maps[index],
                    0.0,
                    1.0,
                ).astype(np.float32)

                ground_truth = (
                    masks[index, 0] > 0.5
                ).astype(np.uint8)

                image_labels.append(label)
                image_scores.append(
                    float(scores[index])
                )

                # Normal images always contribute zero-valued
                # ground truth pixels, even if no mask file exists.
                # Anomalous images require a valid ground truth mask.
                valid_mask = bool(mask_valid[index])

                if label == 0 or valid_mask:

                    pixel_labels.extend(
                        ground_truth.reshape(-1).tolist()
                    )

                    pixel_scores.extend(
                        anomaly_map.reshape(-1).tolist()
                    )

                    anomaly_maps_for_pro.append(
                        anomaly_map
                    )

                    masks_for_pro.append(
                        ground_truth
                    )

                elif label == 1:
                    skipped_anomaly_masks += 1

                total_images += 1

            if batch_index % 25 == 0:
                print(
                    f"Processed {total_images} test images..."
                )

    metrics = calculate_metrics(
        image_labels=image_labels,
        image_scores=image_scores,
        pixel_labels=pixel_labels,
        pixel_scores=pixel_scores,
        anomaly_maps=anomaly_maps_for_pro,
        ground_truth_masks=masks_for_pro,
    )

    print("\nRESULTS:", dataset_name)
    print("-" * 45)
    print("Test images:", total_images)
    print(
        "Images with valid pixel masks:",
        len(masks_for_pro),
    )
    print(
        "Anomalous images skipped for pixel evaluation:",
        skipped_anomaly_masks,
    )
    print(
        "Image AUROC:",
        f"{metrics['image_auroc']:.6f}",
    )
    print(
        "Pixel AUROC:",
        f"{metrics['pixel_auroc']:.6f}",
    )
    print(
        "PRO:",
        f"{metrics['pro']:.6f}",
    )

    return {
        "dataset": dataset_name,
        "test_images": total_images,
        "valid_pixel_masks": len(masks_for_pro),
        "skipped_anomaly_masks": skipped_anomaly_masks,
        **metrics,
    }


def save_results(results):
    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = RESULT_DIR / "zero_shot_results.csv"

    fieldnames = [
        "dataset",
        "test_images",
        "valid_pixel_masks",
        "skipped_anomaly_masks",
        "image_auroc",
        "pixel_auroc",
        "pro",
    ]

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nResults saved:")
    print(csv_path)


def main():
    args = parse_args()

    device = select_device(args.device)

    print("\nZERO-SHOT ANOMALY EVALUATION")
    print("=" * 55)
    print("Datasets:", args.datasets)
    print("Device:", device)
    print("Image size:", args.image_size)
    print("=" * 55)

    model = load_model(
        args,
        device,
    )

    text_features = prepare_text_features(
        model,
        device,
    )

    results = []

    for dataset_name in args.datasets:

        result = evaluate_dataset(
            dataset_name=dataset_name,
            model=model,
            text_features=text_features,
            device=device,
            args=args,
        )

        results.append(result)

    save_results(results)

    print("\nALL DATASET EVALUATIONS COMPLETED")


if __name__ == "__main__":
    main()
