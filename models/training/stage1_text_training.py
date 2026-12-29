
import argparse
import csv
import os
import shutil
from pathlib import Path

import torch
import open_clip

from models.enhanced_model import EnhancedAAClip
from models.losses.anomaly_losses import (
    SegmentationLoss,
    OrthogonalRegularization,
)
from preprocessing.dataset_loader import create_dataloader


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints"


def get_arguments():
    parser = argparse.ArgumentParser(
        description="AA-CLIP Stage 1 Text Adapter Training"
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default="MVTec",
        choices=["MVTec", "VisA", "MPDD", "BTAD"]
    )

    parser.add_argument(
        "--visa-protocol",
        type=str,
        default="1cls",
        choices=["1cls", "2cls_fewshot", "2cls_highshot"]
    )

    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--image-size", type=int, default=336)
    parser.add_argument("--num-workers", type=int, default=0)

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"]
    )

    parser.add_argument(
        "--max-batches",
        type=int,
        default=0,
        help="Limit batches for a smoke test. 0 means all batches."
    )

    parser.add_argument(
        "--resume",
        type=str,
        default="",
        help="Path to a previous full-training checkpoint."
    )

    parser.add_argument(
        "--orthogonal-weight",
        type=float,
        default=0.1
    )

    parser.add_argument(
        "--scheduler-milestones",
        type=int,
        nargs="+",
        default=[16000, 32000]
    )

    parser.add_argument(
        "--scheduler-gamma",
        type=float,
        default=0.5
    )

    return parser.parse_args()


def select_device(device_argument):
    if device_argument == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = device_argument

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but CUDA is unavailable."
        )

    return torch.device(device)


def prepare_prompts(device):
    tokenizer = open_clip.get_tokenizer("ViT-L-14-336")

    prompts = [
        "a normal industrial product",
        "an industrial product with a defect"
    ]

    return tokenizer(prompts).to(device)


def get_checkpoint_path(dataset_name, smoke_test):
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    if smoke_test:
        filename = f"stage1_{dataset_name}_smoke_test.pt"
    else:
        filename = f"stage1_{dataset_name}_latest.pt"

    return CHECKPOINT_DIR / filename


def get_log_path(dataset_name):
    return CHECKPOINT_DIR / f"stage1_{dataset_name}_training_log.csv"


def save_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch,
    global_step,
    average_loss,
    dataset_name,
    image_size,
    smoke_test
):
    checkpoint_path = get_checkpoint_path(
        dataset_name,
        smoke_test
    )

    # Preserve the previously created smoke-test checkpoint
    # if an older script had saved it as the latest checkpoint.
    old_checkpoint = (
        CHECKPOINT_DIR / f"stage1_{dataset_name}_latest.pt"
    )
    smoke_backup = (
        CHECKPOINT_DIR / f"stage1_{dataset_name}_smoke_test.pt"
    )

    if (
        not smoke_test
        and old_checkpoint.exists()
        and not smoke_backup.exists()
    ):
        try:
            old_data = torch.load(
                old_checkpoint,
                map_location="cpu",
                weights_only=False
            )

            if "global_step" not in old_data:
                shutil.copy2(old_checkpoint, smoke_backup)
                print(
                    "Previous checkpoint preserved:",
                    smoke_backup
                )
        except Exception as error:
            print(
                "Warning: Could not inspect previous checkpoint:",
                error
            )

    checkpoint = {
        "stage": 1,
        "dataset": dataset_name,
        "epoch": epoch,
        "global_step": global_step,
        "average_loss": average_loss,
        "text_enhancement": model.text_enhancement.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "model_name": model.config.model_name,
        "image_size": image_size,
        "training_mode": (
            "smoke_test" if smoke_test else "full_training"
        )
    }

    temporary_path = checkpoint_path.with_suffix(".tmp")

    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, checkpoint_path)

    print("Checkpoint saved:", checkpoint_path)


def load_checkpoint(
    checkpoint_path,
    model,
    optimizer,
    scheduler,
    dataset_name,
    image_size,
    device
):
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    required_fields = [
        "stage",
        "dataset",
        "epoch",
        "global_step",
        "text_enhancement",
        "optimizer",
        "scheduler",
        "image_size"
    ]

    missing = [
        key for key in required_fields
        if key not in checkpoint
    ]

    if missing:
        raise RuntimeError(
            "This checkpoint does not contain the information "
            "required for safe training resumption. Missing: "
            + ", ".join(missing)
        )

    if checkpoint["stage"] != 1:
        raise RuntimeError("The supplied checkpoint is not Stage 1.")

    if checkpoint["dataset"] != dataset_name:
        raise RuntimeError(
            "Checkpoint dataset does not match the requested dataset."
        )

    if checkpoint["image_size"] != image_size:
        raise RuntimeError(
            "Checkpoint image size does not match the current setting."
        )

    if checkpoint.get("training_mode") == "smoke_test":
        raise RuntimeError(
            "A smoke-test checkpoint cannot be used to resume "
            "full training."
        )

    if checkpoint.get("model_name") != model.config.model_name:
        raise RuntimeError(
            "Checkpoint model architecture does not match."
        )

    model.text_enhancement.load_state_dict(
        checkpoint["text_enhancement"]
    )

    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])

    start_epoch = int(checkpoint["epoch"])
    global_step = int(checkpoint["global_step"])

    print("\nTraining checkpoint restored.")
    print("Previous completed epochs:", start_epoch)
    print("Previous optimizer steps:", global_step)
    print("Previous loss:", checkpoint["average_loss"])

    return start_epoch, global_step


def append_training_log(
    dataset_name,
    epoch,
    global_step,
    average_loss,
    segmentation_loss,
    orthogonal_loss,
    learning_rate
):
    log_path = get_log_path(dataset_name)

    file_exists = log_path.exists()

    with open(
        log_path,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow([
                "epoch",
                "global_step",
                "total_loss",
                "segmentation_loss",
                "orthogonal_loss",
                "learning_rate"
            ])

        writer.writerow([
            epoch,
            global_step,
            average_loss,
            segmentation_loss,
            orthogonal_loss,
            learning_rate
        ])


def train_stage1(args):
    device = select_device(args.device)
    smoke_test = args.max_batches > 0

    if device.type == "cpu" and not smoke_test:
        raise RuntimeError(
            "Full Stage 1 training on CPU is not recommended. "
            "Use a CUDA GPU. CPU is allowed only for limited "
            "smoke tests with --max-batches."
        )

    if args.epochs <= 0:
        raise ValueError("Epochs must be greater than zero.")

    if args.batch_size <= 0:
        raise ValueError("Batch size must be greater than zero.")

    if args.max_batches < 0:
        raise ValueError("max-batches cannot be negative.")

    if args.orthogonal_weight < 0:
        raise ValueError("Orthogonal weight cannot be negative.")

    if args.scheduler_gamma <= 0:
        raise ValueError("Scheduler gamma must be positive.")

    if any(value <= 0 for value in args.scheduler_milestones):
        raise ValueError("Scheduler milestones must be positive.")

    print("\n" + "=" * 60)
    print("AA-CLIP STAGE 1: TEXT ADAPTER TRAINING")
    print("=" * 60)

    print("Dataset:", args.dataset)
    print("Device:", device)
    print("Epochs:", args.epochs)
    print("Batch size:", args.batch_size)
    print("Learning rate:", args.learning_rate)
    print("Smoke test:", smoke_test)

    print("\nLoading training dataset...")

    train_loader = create_dataloader(
        dataset_name=args.dataset,
        split="train",
        batch_size=args.batch_size,
        image_size=args.image_size,
        visa_protocol=args.visa_protocol,
        normal_only=True,
        shuffle=True,
        num_workers=args.num_workers
    )

    print("Training images:", len(train_loader.dataset))

    print("\nLoading Enhanced AA-CLIP model...")

    model = EnhancedAAClip(device=str(device))
    model.configure_training_stage(1)
    model.train()

    text_tokens = prepare_prompts(device)

    print("Text prompt tensor shape:", text_tokens.shape)

    segmentation_loss = SegmentationLoss()
    orthogonal_loss = OrthogonalRegularization()

    optimizer = torch.optim.Adam(
        model.text_enhancement.parameters(),
        lr=args.learning_rate,
        betas=(0.5, 0.999)
    )

    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=args.scheduler_milestones,
        gamma=args.scheduler_gamma
    )

    start_epoch = 0
    global_step = 0

    if args.resume:
        if smoke_test:
            raise RuntimeError(
                "Do not combine --resume with a smoke test."
            )

        start_epoch, global_step = load_checkpoint(
            checkpoint_path=args.resume,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            dataset_name=args.dataset,
            image_size=args.image_size,
            device=device
        )

    if start_epoch >= args.epochs:
        raise RuntimeError(
            "The checkpoint has already reached the requested "
            "number of epochs. Increase --epochs to continue."
        )

    print("\nStarting training...")

    for epoch in range(start_epoch, args.epochs):
        model.train()

        total_epoch_loss = 0.0
        total_segmentation_loss = 0.0
        total_orthogonal_loss = 0.0
        batches_processed = 0

        print(f"\nEpoch {epoch + 1}/{args.epochs}")

        for batch_index, batch in enumerate(train_loader):
            if (
                args.max_batches > 0
                and batch_index >= args.max_batches
            ):
                break

            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            labels = batch["label"].to(device)

            if torch.any(labels != 0):
                raise RuntimeError(
                    "Stage 1 normal-only training received "
                    "an anomalous image."
                )

            with torch.no_grad():
                patch_features, _ = model.encode_image(images)

            text_features = model.encode_text(text_tokens)

            anomaly_maps = model.predict_anomaly_map(
                patch_features,
                text_features
            )

            batch_segmentation_loss = 0.0

            for anomaly_map in anomaly_maps:
                loss_values = segmentation_loss(
                    anomaly_map,
                    masks
                )

                batch_segmentation_loss = (
                    batch_segmentation_loss
                    + loss_values["total"]
                )

            batch_segmentation_loss = (
                batch_segmentation_loss / len(anomaly_maps)
            )

            batch_orthogonal_loss = orthogonal_loss(
                model.text_enhancement
            )

            total_loss = (
                batch_segmentation_loss
                + args.orthogonal_weight * batch_orthogonal_loss
            )

            optimizer.zero_grad(set_to_none=True)

            total_loss.backward()
            optimizer.step()

            # Scheduler uses optimizer-step milestones.
            scheduler.step()
            global_step += 1

            total_epoch_loss += total_loss.item()
            total_segmentation_loss += (
                batch_segmentation_loss.item()
            )
            total_orthogonal_loss += (
                batch_orthogonal_loss.item()
            )

            batches_processed += 1

            if batch_index == 0 or (batch_index + 1) % 10 == 0:
                print(
                    f"Batch {batch_index + 1} | "
                    f"Total Loss: {total_loss.item():.6f} | "
                    f"Segmentation Loss: "
                    f"{batch_segmentation_loss.item():.6f} | "
                    f"Orthogonal Loss: "
                    f"{batch_orthogonal_loss.item():.6f}"
                )

        if batches_processed == 0:
            raise RuntimeError("No training batches were processed.")

        average_loss = total_epoch_loss / batches_processed
        average_segmentation_loss = (
            total_segmentation_loss / batches_processed
        )
        average_orthogonal_loss = (
            total_orthogonal_loss / batches_processed
        )

        current_lr = optimizer.param_groups[0]["lr"]

        print("\nEpoch summary")
        print("-" * 40)
        print(f"Total loss: {average_loss:.6f}")
        print(
            f"Segmentation loss: "
            f"{average_segmentation_loss:.6f}"
        )
        print(
            f"Orthogonal loss: "
            f"{average_orthogonal_loss:.6f}"
        )
        print("Batches processed:", batches_processed)
        print("Global optimizer steps:", global_step)
        print("Learning rate:", current_lr)

        append_training_log(
            dataset_name=args.dataset,
            epoch=epoch + 1,
            global_step=global_step,
            average_loss=average_loss,
            segmentation_loss=average_segmentation_loss,
            orthogonal_loss=average_orthogonal_loss,
            learning_rate=current_lr
        )

        save_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch + 1,
            global_step=global_step,
            average_loss=average_loss,
            dataset_name=args.dataset,
            image_size=args.image_size,
            smoke_test=smoke_test
        )

    print("\n" + "=" * 60)
    print("STAGE 1 TRAINING FINISHED")
    print("=" * 60)
    print("Dataset:", args.dataset)
    print("Checkpoint directory:", CHECKPOINT_DIR)
    print("Training log:", get_log_path(args.dataset))


def main():
    args = get_arguments()
    train_stage1(args)


if __name__ == "__main__":
    main()
