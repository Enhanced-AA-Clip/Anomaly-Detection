
import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

WORKSPACE = Path(r"D:\Major Project\Enhanced_AA_CLIP_Local")

AUDIT_FILE = (
    WORKSPACE / "preprocessing" / "reports"
    / "mask_pixel_audit.csv"
)

OUTPUT_FILE = (
    WORKSPACE / "preprocessing" / "reports"
    / "BTAD_empty_mask_images.jpg"
)

samples = []

with open(AUDIT_FILE, "r", encoding="utf-8-sig", newline="") as f:
    for row in csv.DictReader(f):
        if (
            row["dataset"] == "BTAD"
            and row["maximum_pixel"] == "0"
        ):
            samples.append(row)

if not samples:
    raise RuntimeError("No empty BTAD masks found.")

columns = 3
cell_width = 360
cell_height = 290
rows = (len(samples) + columns - 1) // columns

sheet = Image.new(
    "RGB",
    (columns * cell_width, rows * cell_height),
    "white"
)

draw = ImageDraw.Draw(sheet)

try:
    font = ImageFont.truetype("arial.ttf", 17)
except OSError:
    font = ImageFont.load_default()

for index, row in enumerate(samples):

    mask_path = Path(row["mask_path"])

    # BTAD mask layout:
    # ground_truth/<category>/ko/<filename>
    # Corresponding image:
    # test/<category>/ko/<filename>
    category_dir = mask_path.parent.parent.parent

    image_path = (
        category_dir
        / "test"
        / "ko"
        / mask_path.name
    )

    x = (index % columns) * cell_width
    y = (index // columns) * cell_height

    draw.text(
        (x + 10, y + 8),
        f"Category {row['category']} | {mask_path.name}",
        fill="black",
        font=font
    )

    if not image_path.is_file():
        draw.text(
            (x + 10, y + 40),
            f"Image not found: {image_path}",
            fill="red",
            font=font
        )
        continue

    with Image.open(image_path) as img:
        img = img.convert("RGB")
        img.thumbnail((cell_width - 20, cell_height - 55))
        sheet.paste(img, (x + 10, y + 38))

    draw.text(
        (x + 10, y + cell_height - 18),
        "Label: anomalous | Mask: empty",
        fill="red",
        font=font
    )

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
sheet.save(OUTPUT_FILE, quality=95)

print("BTAD EMPTY-MASK IMAGE INSPECTION COMPLETED")
print("Images:", len(samples))
print("Saved to:", OUTPUT_FILE)
