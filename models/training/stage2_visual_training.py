
import argparse
import csv
import os
from pathlib import Path

import torch
import torch.nn.functional as F
import open_clip

from torch.utils.data import ConcatDataset, DataLoader

from preprocessing.dataset_loader import create_dataloader
from models.enhanced_model import EnhancedAAClip
from models.losses.anomaly_losses import (
    SegmentationLoss,
    ImageClassificationLoss,
    OrthogonalRegularization,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints"
LOG_DIR = PROJECT_ROOT / "models" / "training" / "logs"

DEFAULT_STAGE1_CHECKPOINT = (
    CHECKPOINT_DIR / "stage1_MVTec_latest.pt"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Stage 2: Normal-only visual adapter training"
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
        default=str(DEFAULT_STAGE1_CHECKPOINT),
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=5e-4,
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

    parser.add_argument(
        "--max-batches",
        type=int,
        default=0,
        help="Use 1 for a smoke test. Use 0 for full training.",
    )

    parser.add_argument(
        "--orthogonal-weight",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--classification-weight",
        type=float,
        default=1.0,
    )

    return parser.parse_args()


def select_device(device_name, smoke_test):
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

    if device.type == "cpu" and not smoke_test:
        raise RuntimeError(
            "Full Stage 2 training should not be run on the "
            "current CPU-only setup. Use --max-batches 1 "
            "for a smoke test, or use a CUDA GPU for full training."
        )

    return device


def build_training_dataset(args):
    datasets = []

    print("\nBUILDING NORMAL-ONLY TRAINING DATA")
    print("=" * 55)

    for dataset_name in args.datasets:

        print(f"\nLoading {dataset_name}...")

        loader = create_dataloader(
            dataset_name=dataset_name,
            split="train",
            batch_size=args.batch_size,
            image_size=args.image_size,
            visa_protocol="1cls",
            normal_only=True,
            shuffle=True,
            num_workers=args.num_workers,
        )

        dataset = loader.dataset

        if len(dataset) == 0:
            raise RuntimeError(
                f"No training images found for {dataset_name}."
            )

        datasets.append(dataset)

        print(
            f"{dataset_name}: "
            f"{len(dataset)} normal training images"
        )

    combined_dataset = ConcatDataset(datasets)

    combined_loader = DataLoader(
        combined_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    print("\n" + "=" * 55)
    print("TOTAL NORMAL TRAINING IMAGES:", len(combined_dataset))
    print("DATASETS:", ", ".join(args.datasets))
    print("=" * 55)

    return combined_loader


def load_stage1_checkpoint(model, checkpoint_path):
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Stage 1 checkpoint not found: {checkpoint_path}"
        )

    print("\nLoading Stage 1 text adapter checkpoint...")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if "text_enhancement" not in checkpoint:
        raise KeyError(
            "The Stage 1 checkpoint does not contain "
            "'text_enhancement'."
        )

    model.text_enhancement.load_state_dict(
        checkpoint["text_enhancement"],
        strict=True,
    )

    print("Stage 1 text adapter loaded successfully.")
    print("Source dataset:", checkpoint.get("dataset"))
    print("Source epoch:", checkpoint.get("epoch"))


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

    print("\nText features prepared.")
    print("Text feature shape:", tuple(text_features.shape))

    return text_features.detach()


def prepare_anomaly_map(anomaly_map):
    if anomaly_map.dim() == 3:
        anomaly_map = anomaly_map.unsqueeze(1)

    if anomaly_map.dim() != 4:
        raise ValueError(
            "Unexpected anomaly map shape: "
            f"{tuple(anomaly_map.shape)}"
        )

    return anomaly_map


def calculate_losses(
    model,
    images,
    masks,
    labels,
    text_features,
    segmentation_loss,
    classification_loss,
    orthogonal_regularization,
    args,
):
    # Do NOT use torch.no_grad() here.
    # Gradients must pass through frozen CLIP layers
    # to update the visual adapters.

    patch_features, detection_features = model.encode_image(
        images
    )

    anomaly_maps = model.predict_anomaly_map(
        patch_features,
        text_features,
    )

    segmentation_losses = []

    for anomaly_map in anomaly_maps:
        anomaly_map = prepare_anomaly_map(anomaly_map)

        if anomaly_map.shape[-2:] != masks.shape[-2:]:
            anomaly_map = F.interpolate(
                anomaly_map,
                size=masks.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        loss_parts = segmentation_loss(
            anomaly_map,
            masks,
        )

        segmentation_losses.append(loss_parts["total"])

    segmentation_total = torch.stack(
        segmentation_losses
    ).mean()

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

    classification_total = classification_loss(
        logits,
        labels,
    )

    orthogonal_total = orthogonal_regularization(
        model.visual_enhancement
    )

    total_loss = (
        segmentation_total
        + args.classification_weight * classification_total
        + args.orthogonal_weight * orthogonal_total
    )

    return {
        "total": total_loss,
        "segmentation": segmentation_total,
        "classification": classification_total,
        "orthogonal": orthogonal_total,
    }


def save_checkpoint(
    model,
    optimizer,
    epoch,
    average_loss,
    args,
    smoke_test,
    optimizer_steps,
):
    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if smoke_test:
        filename = "stage2_all_datasets_smoke_test.pt"
    else:
        filename = "stage2_all_datasets_latest.pt"

    checkpoint_path = CHECKPOINT_DIR / filename

    checkpoint = {
        "stage": 2,
        "datasets": args.datasets,
        "training_protocol": "normal_only",
        "epoch": epoch,
        "average_loss": average_loss,
        "visual_enhancement": (
            model.visual_enhancement.state_dict()
        ),
        "text_enhancement": (
            model.text_enhancement.state_dict()
        ),
        "optimizer": optimizer.state_dict(),
        "optimizer_steps": optimizer_steps,
        "model_name": model.config.model_name,
        "image_size": args.image_size,
        "smoke_test": smoke_test,
    }

    torch.save(
        checkpoint,
        checkpoint_path,
    )

    print("\nCheckpoint saved:")
    print(checkpoint_path)

    return checkpoint_path


def train(args):
    smoke_test = args.max_batches > 0

    device = select_device(
        args.device,
        smoke_test,
    )

    print("\nSTAGE 2: VISUAL ADAPTER TRAINING")
    print("=" * 55)
    print("Device:", device)
    print("Datasets:", args.datasets)
    print("Epochs:", args.epochs)
    print("Batch size:", args.batch_size)
    print("Smoke test:", smoke_test)
    print("=" * 55)

    if args.batch_size < 1 or args.epochs < 1:
        raise ValueError(
            "Batch size and epochs must be positive."
        )

    if args.max_batches < 0:
        raise ValueError(
            "max-batches cannot be negative."
        )

    # Build normal-only training data.
    train_loader = build_training_dataset(args)

    # Initialize the Enhanced AA-CLIP model.
    print("\nInitializing Enhanced AA-CLIP...")

    model = EnhancedAAClip(
        device=str(device)
    )

    # Load the trained Stage 1 text adapters.
    load_stage1_checkpoint(
        model,
        args.stage1_checkpoint,
    )

    # Stage 2 freezes CLIP and text adapters
    # and enables the visual enhancement module.
    model.configure_training_stage(2)

    model.to(device)
    model.train()

    trainable_parameters = [
        parameter
        for parameter in model.visual_enhancement.parameters()
        if parameter.requires_grad
    ]

    if not trainable_parameters:
        raise RuntimeError(
            "No trainable visual adapter parameters found."
        )

    trainable_count = sum(
        parameter.numel()
        for parameter in trainable_parameters
    )

    print(
        "\nTrainable visual parameters:",
        f"{trainable_count:,}",
    )

    # Prepare fixed text features.
    text_features = prepare_text_features(
        model,
        device,
    )

    segmentation_loss = SegmentationLoss()

    classification_loss = ImageClassificationLoss()

    orthogonal_regularization = OrthogonalRegularization()

    optimizer = torch.optim.Adam(
        trainable_parameters,
        lr=args.learning_rate,
    )

    LOG_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_path = LOG_DIR / "stage2_training_log.csv"

    optimizer_steps = 0

    with open(
        log_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.writer(csv_file)

        writer.writerow([
            "epoch",
            "batch",
            "total_loss",
            "segmentation_loss",
            "classification_loss",
            "orthogonal_loss",
        ])

        for epoch in range(1, args.epochs + 1):

            model.train()

            epoch_total = 0.0
            epoch_segmentation = 0.0
            epoch_classification = 0.0
            epoch_orthogonal = 0.0
            batches_processed = 0

            print(f"\nStarting epoch {epoch}/{args.epochs}")

            for batch_index, batch in enumerate(
                train_loader,
                start=1,
            ):

                images = batch["image"].to(
                    device,
                    non_blocking=True,
                )

                masks = batch["mask"].to(
                    device,
                    non_blocking=True,
                )

                labels = batch["label"].to(
                    device,
                    non_blocking=True,
                )

                # Strictly enforce normal-only training.
                if torch.any(labels != 0):
                    raise RuntimeError(
                        "An anomalous training image was detected. "
                        "Training stopped to protect the "
                        "normal-only protocol."
                    )

                optimizer.zero_grad(
                    set_to_none=True
                )

                losses = calculate_losses(
                    model=model,
                    images=images,
                    masks=masks,
                    labels=labels,
                    text_features=text_features,
                    segmentation_loss=segmentation_loss,
                    classification_loss=classification_loss,
                    orthogonal_regularization=(
                        orthogonal_regularization
                    ),
                    args=args,
                )

                if not torch.isfinite(losses["total"]):
                    raise RuntimeError(
                        "Non-finite loss encountered. "
                        "Training stopped."
                    )

                losses["total"].backward()

                optimizer.step()

                optimizer_steps += 1
                batches_processed += 1

                total_value = losses["total"].item()
                segmentation_value = (
                    losses["segmentation"].item()
                )
                classification_value = (
                    losses["classification"].item()
                )
                orthogonal_value = (
                    losses["orthogonal"].item()
                )

                epoch_total += total_value
                epoch_segmentation += segmentation_value
                epoch_classification += classification_value
                epoch_orthogonal += orthogonal_value

                writer.writerow([
                    epoch,
                    batch_index,
                    total_value,
                    segmentation_value,
                    classification_value,
                    orthogonal_value,
                ])

                csv_file.flush()

                print(
                    f"Epoch {epoch} | "
                    f"Batch {batch_index} | "
                    f"Total: {total_value:.6f} | "
                    f"Segmentation: {segmentation_value:.6f} | "
                    f"Classification: {classification_value:.6f} | "
                    f"Orthogonal: {orthogonal_value:.6f}"
                )

                if (
                    args.max_batches > 0
                    and batch_index >= args.max_batches
                ):
                    break

            if batches_processed == 0:
                raise RuntimeError(
                    "No training batches were processed."
                )

            average_loss = (
                epoch_total / batches_processed
            )

            print("\nEPOCH SUMMARY")
            print("-" * 45)
            print("Epoch:", epoch)
            print("Batches:", batches_processed)
            print(f"Average loss: {average_loss:.6f}")
            print(
                "Average segmentation loss:",
                f"{epoch_segmentation / batches_processed:.6f}",
            )
            print(
                "Average classification loss:",
                f"{epoch_classification / batches_processed:.6f}",
            )
            print(
                "Average orthogonal loss:",
                f"{epoch_orthogonal / batches_processed:.6f}",
            )

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                average_loss=average_loss,
                args=args,
                smoke_test=smoke_test,
                optimizer_steps=optimizer_steps,
            )

            # A smoke test intentionally runs only one epoch.
            if smoke_test:
                break

    print("\nSTAGE 2 TRAINING COMPLETED")
    print("Training log:", log_path)


if __name__ == "__main__":
    arguments = parse_args()
    train(arguments)
