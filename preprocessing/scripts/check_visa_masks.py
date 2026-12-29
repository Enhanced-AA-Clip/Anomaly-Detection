
import csv
from pathlib import Path
from PIL import Image
import random

BASE = Path(r"D:\Major Project\Enhanced_AA_CLIP_Local")
CSV_FILE = BASE / "data_analysis" / "results" / "image_inventory.csv"

random.seed(42)

with open(CSV_FILE, newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

visa_rows = [
    r for r in rows
    if r["dataset"] == "VisA"
    and r["label"] == "anomalous"
    and r["mask_path"]
]

samples = random.sample(visa_rows, min(10, len(visa_rows)))

print("\nVISA ANOMALOUS IMAGE AND MASK CHECK\n")

for i, row in enumerate(samples, 1):
    image_path = Path(row["image_path"])
    mask_path = Path(row["mask_path"])

    with Image.open(image_path) as image:
        image_size = image.size

    with Image.open(mask_path) as mask:
        mask = mask.convert("L")
        pixels = list(mask.getdata())
        white_pixels = sum(p > 0 for p in pixels)
        coverage = 100 * white_pixels / len(pixels)

    print(f"\nSample {i}")
    print("Category:", row["category"])
    print("Image:", image_path.name)
    print("Image size:", image_size)
    print("Mask:", mask_path.name)
    print(f"Defect mask coverage: {coverage:.4f}%")
