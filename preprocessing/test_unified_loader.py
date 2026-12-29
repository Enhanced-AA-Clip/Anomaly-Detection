
import torch

from preprocessing.dataset_loader import (
    IndustrialAnomalyDataset
)


def test_dataset(dataset_name, split, protocol="1cls"):

    print("\n" + "=" * 55)
    print(f"TESTING: {dataset_name} | {split}")
    print("=" * 55)

    dataset = IndustrialAnomalyDataset(
        dataset_name=dataset_name,
        split=split,
        image_size=336,
        visa_protocol=protocol,
        normal_only=True
    )

    print("Total images:", len(dataset))

    sample = dataset[0]

    print("Image shape:", tuple(sample["image"].shape))
    print("Mask shape:", tuple(sample["mask"].shape))
    print("Label:", sample["label"].item())
    print("Mask valid:", sample["mask_valid"].item())
    print("Class:", sample["class_name"])
    print("Image path:", sample["image_path"])

    assert sample["image"].shape == (3, 336, 336)
    assert sample["mask"].shape == (1, 336, 336)
    assert sample["image"].dtype == torch.float32
    assert sample["mask"].dtype == torch.float32

    print("TEST PASSED")


def main():

    # Normal-only training and test sets.
    for name in ("MVTec", "MPDD", "BTAD"):
        test_dataset(name, "train")
        test_dataset(name, "test")

    # VisA official 1-class protocol.
    test_dataset("VisA", "train", "1cls")
    test_dataset("VisA", "test", "1cls")

    # Also verify official few-shot CSV training.
    test_dataset("VisA", "train", "2cls_fewshot")

    print("\nALL DATASET LOADER TESTS PASSED")


if __name__ == "__main__":
    main()
