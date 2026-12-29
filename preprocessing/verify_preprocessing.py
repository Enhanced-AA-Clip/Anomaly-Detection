
import sys
import torch

sys.path.insert(0, r"D:\Major Project\AA-CLIP_Official")

from dataset import BaseSingleClassDataset
from dataset.constants import DATA_PATH

metadata_path = (
    r"D:\Major Project\AA-CLIP_Official"
    r"\dataset\metadata\MVTec\full-shot.jsonl"
)

dataset = BaseSingleClassDataset(
    data_path=DATA_PATH["MVTec"],
    meta_path=metadata_path,
    img_size=518,
    class_name="grid",
)

sample = dataset[0]

image = sample["image"]
mask = sample["mask"]

print("PREPROCESSING VERIFICATION")
print("--------------------------")

print("Image shape:", tuple(image.shape))
print("Mask shape:", tuple(mask.shape))

print("Image data type:", image.dtype)
print("Mask data type:", mask.dtype)

print("Image minimum:", image.min().item())
print("Image maximum:", image.max().item())

print("Image mean:", image.mean().item())
print("Image standard deviation:", image.std().item())

print("Mask unique values:", torch.unique(mask).tolist())

print("\nPreprocessing verification completed.")
