
import csv
from pathlib import Path
from PIL import Image, ImageDraw

BASE = Path(r"D:\Major Project\Enhanced_AA_CLIP_Local")
CSV_FILE = BASE / "data_analysis" / "results" / "image_inventory.csv"
OUTPUT = BASE / "preprocessing" / "reports" / "VisA_defect_crops.jpg"

with open(CSV_FILE, newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

samples = [
    r for r in rows
    if r["dataset"] == "VisA"
    and r["label"] == "anomalous"
    and r["mask_path"]
]

results = []

for row in samples:
    with Image.open(row["mask_path"]) as source:
        mask = source.convert("L")
        bbox = mask.point(lambda p: 255 if p > 0 else 0).getbbox()

    if bbox:
        total = mask.width * mask.height
        defect = sum(p > 0 for p in mask.getdata())
        coverage = defect / total * 100
        results.append((coverage, row, bbox))

# Select samples with different defect sizes.
results.sort(key=lambda x: x[0])

selected = []
if results:
    indexes = [0, len(results) // 4, len(results) // 2,
               3 * len(results) // 4, len(results) - 1]
    selected = [results[i] for i in indexes]

W, H = 420, 350
canvas = Image.new("RGB", (W * 3, H * len(selected)), "white")
draw = ImageDraw.Draw(canvas)

for i, (coverage, row, bbox) in enumerate(selected):
    image = Image.open(row["image_path"]).convert("RGB")
    mask = Image.open(row["mask_path"]).convert("L")

    x1, y1, x2, y2 = bbox
    margin = max(30, int(max(x2-x1, y2-y1) * 0.8))

    left = max(0, x1 - margin)
    top = max(0, y1 - margin)
    right = min(image.width, x2 + margin)
    bottom = min(image.height, y2 + margin)

    image_crop = image.crop((left, top, right, bottom))
    mask_crop = mask.crop((left, top, right, bottom))

    overlay = image_crop.copy()
    red = Image.new("RGB", overlay.size, (255, 0, 0))
    overlay = Image.composite(
        red, overlay,
        mask_crop.point(lambda p: 180 if p > 0 else 0)
    )

    panels = [image_crop, mask_crop.convert("RGB"), overlay]
    titles = ["Defect crop", "Mask crop", "Overlay"]

    y = i * H
    draw.text((10, y + 5),
              f"{row['category']} | Coverage: {coverage:.4f}%",
              fill="black")

    for j, (panel, title) in enumerate(zip(panels, titles)):
        panel.thumbnail((390, 285))
        x = j * W
        draw.text((x + 10, y + 30), title, fill="black")
        canvas.paste(panel, (x + 10, y + 55))

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
canvas.save(OUTPUT, quality=95)

print("Saved:", OUTPUT)
print("Samples selected:", len(selected))
