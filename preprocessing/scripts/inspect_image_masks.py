
import csv
import random
from pathlib import Path

from PIL import Image, ImageDraw

BASE = Path(r"D:\Major Project\Enhanced_AA_CLIP_Local")
INVENTORY = BASE / "data_analysis" / "results" / "image_inventory.csv"
OUTPUT = BASE / "preprocessing" / "reports" / "image_mask_inspection"

OUTPUT.mkdir(parents=True, exist_ok=True)

SAMPLES_PER_DATASET = 3
TILE_WIDTH = 300
TILE_HEIGHT = 340

random.seed(42)

with open(INVENTORY, newline="", encoding="utf-8-sig") as f:
    records = list(csv.DictReader(f))

datasets = ["MVTec AD", "VisA", "BTAD", "MPDD"]

for dataset in datasets:
    candidates = [
        row for row in records
        if row["dataset"] == dataset
        and row["label"] == "anomalous"
        and row["mask_path"]
        and Path(row["image_path"]).is_file()
        and Path(row["mask_path"]).is_file()
    ]

    if not candidates:
        print(f"No valid samples found for {dataset}")
        continue

    samples = random.sample(
        candidates,
        min(SAMPLES_PER_DATASET, len(candidates))
    )

    canvas = Image.new(
        "RGB",
        (TILE_WIDTH * 3, TILE_HEIGHT * len(samples)),
        "white"
    )

    draw = ImageDraw.Draw(canvas)

    for index, row in enumerate(samples):
        image = Image.open(row["image_path"]).convert("RGB")
        mask = Image.open(row["mask_path"]).convert("L")

        # Display copies only; original files remain unchanged.
        image.thumbnail((TILE_WIDTH - 20, 270))
        mask = mask.resize(image.size, Image.Resampling.NEAREST)

        overlay = image.copy()
        red = Image.new("RGB", image.size, (255, 0, 0))
        overlay = Image.composite(
            red,
            overlay,
            mask.point(lambda p: 120 if p > 0 else 0)
        )

        y = index * TILE_HEIGHT

        draw.text((10, y + 5), f"{dataset} - {row['category']}", fill="black")

        x_positions = [0, TILE_WIDTH, TILE_WIDTH * 2]
        panels = [image, mask.convert("RGB"), overlay]
        titles = ["Original", "Ground-truth mask", "Overlay"]

        for x, panel, title in zip(x_positions, panels, titles):
            draw.text((x + 10, y + 25), title, fill="black")
            canvas.paste(panel, (x + 10, y + 50))

    safe_name = dataset.replace(" ", "_")
    output_file = OUTPUT / f"{safe_name}_inspection.jpg"
    canvas.save(output_file, quality=95)

    print(f"Saved: {output_file}")

print("\nVisual inspection sheets created.")
