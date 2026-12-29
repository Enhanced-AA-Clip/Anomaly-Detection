
import os
import sys
import torch
from torch.utils.data import DataLoader

# Run imports from the official repository
REPO_PATH = r"D:\Major Project\AA-CLIP_Official"
os.chdir(REPO_PATH)
sys.path.insert(0, REPO_PATH)

from dataset import get_dataset

print("TRAINING BATCH INTEGRATION TEST")
print("--------------------------------")

# Current training configuration
dataset_name = "VisA"
img_size = 518
training_mode = "few_shot"
shot = 32

# Load both training datasets
text_dataset, image_dataset = get_dataset(
    dataset_name,
    img_size,
    training_mode,
    shot,
    "train",
)

print("\nDataset loading:")
print("Text dataset records:", len(text_dataset))
print("Image dataset records:", len(image_dataset))

# Create small CPU DataLoaders
text_loader = DataLoader(
    text_dataset,
    batch_size=2,
    shuffle=False,
    num_workers=0,
)

image_loader = DataLoader(
    image_dataset,
    batch_size=2,
    shuffle=False,
    num_workers=0,
)

# Check Stage 1 batch
print("\nSTAGE 1: TEXT ADAPTER BATCH")

text_batch = next(iter(text_loader))

required_fields = [
    "image",
    "mask",
    "label",
    "class_name",
    "mask_valid",
]

for field in required_fields:
    assert field in text_batch, f"Missing field: {field}"

print("Image shape:", tuple(text_batch["image"].shape))
print("Mask shape:", tuple(text_batch["mask"].shape))
print("Labels:", text_batch["label"].tolist())
print("Mask validity:", text_batch["mask_valid"].tolist())
print("Class names:", text_batch["class_name"])

assert text_batch["image"].shape == (2, 3, 518, 518)
assert text_batch["mask"].shape == (2, 1, 518, 518)
assert text_batch["mask_valid"].dtype == torch.bool

# Check Stage 2 batch
print("\nSTAGE 2: IMAGE ADAPTER BATCH")

image_batch = next(iter(image_loader))

for field in required_fields:
    assert field in image_batch, f"Missing field: {field}"

print("Image shape:", tuple(image_batch["image"].shape))
print("Mask shape:", tuple(image_batch["mask"].shape))
print("Labels:", image_batch["label"].tolist())
print("Mask validity:", image_batch["mask_valid"].tolist())
print("Class names:", image_batch["class_name"])

assert image_batch["image"].shape == (2, 3, 518, 518)
assert image_batch["mask"].shape == (2, 1, 518, 518)
assert image_batch["mask_valid"].dtype == torch.bool

# Check finite image and mask values
assert torch.isfinite(text_batch["image"]).all()
assert torch.isfinite(text_batch["mask"]).all()
assert torch.isfinite(image_batch["image"]).all()
assert torch.isfinite(image_batch["mask"]).all()

print("\nALL TRAINING BATCH CHECKS PASSED.")
