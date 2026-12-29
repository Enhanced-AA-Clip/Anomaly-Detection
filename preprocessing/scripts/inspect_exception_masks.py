
import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

WORKSPACE = Path(r"D:\Major Project\Enhanced_AA_CLIP_Local")

AUDIT_FILE = (
    WORKSPACE / "preprocessing" / "reports"
    / "mask_pixel_audit.csv"
)

MASK_INVENTORY = (
    WORKSPACE / "data_analysis" / "results"
    / "mask_inventory.csv"
)

OUTPUT_DIR = (
    WORKSPACE / "preprocessing" / "reports"
)

OUTPUT_FILE = OUTPUT_DIR / "exception_mask_inspection.jpg"

THUMB_WIDTH = 340
THUMB_HEIGHT = 240
ROW_HEIGHT = 300
LEFT_MARGIN = 20

# Read image paths associated with each mask.
mask_to_image = {}

with open(MASK_INVENTORY, "r", encoding="utf-8-sig", newline="") as f:
    for row in csv.DictReader(f):
        mask_to_image[
            str(Path(row["mask_path"]).resolve()).lower()
        ] = row["image_path"]

# Read audit and select exceptions.
exceptions = []

with open(AUDIT_FILE, "r", encoding="utf-8-sig", newline="") as f:
    for row in csv.DictReader(f):
        dataset = row["dataset"]
        maximum = int(row["maximum_pixel"])

        is_btad_empty = (
            dataset == "BTAD" and maximum == 0
        )

        is_mpdd_unusual = (
            dataset == "MPDD" and maximum != 255
        )

        if is_btad_empty or is_mpdd_unusual:
            mask_path = row["mask_path"]
            image_path = mask_to_image.get(
                str(Path(mask_path).resolve()).lower()
            )

            exceptions.append({
                "dataset": dataset,
                "category": row["category"],
                "image_path": image_path,
                "mask_path": mask_path,
                "maximum": maximum,
                "coverage": row["defect_coverage_percent"]
            })

if not exceptions:
    raise RuntimeError("No exception masks were found.")

# Prepare contact sheet.
sheet_width = LEFT_MARGIN * 2 + THUMB_WIDTH * 3
sheet_height = 80 + ROW_HEIGHT * len(exceptions)

sheet = Image.new(
    "RGB",
    (sheet_width, sheet_height),
    "white"
)

draw = ImageDraw.Draw(sheet)

try:
    font = ImageFont.truetype("arial.ttf", 18)
    small_font = ImageFont.truetype("arial.ttf", 14)
except OSError:
    font = ImageFont.load_default()
    small_font = ImageFont.load_default()

draw.text(
    (LEFT_MARGIN, 20),
    f"Exception Mask Inspection - {len(exceptions)} samples",
    fill="black",
    font=font
)

for index, item in enumerate(exceptions):

    y = 80 + index * ROW_HEIGHT

    image_path = item["image_path"]
    mask_path = item["mask_path"]

    draw.text(
        (LEFT_MARGIN, y),
        (
            f"{item['dataset']} | Category: {item['category']} "
            f"| Max pixel: {item['maximum']} "
            f"| Coverage: {item['coverage']}%"
        ),
        fill="black",
        font=small_font
    )

    if not image_path or not Path(image_path).is_file():
        draw.text(
            (LEFT_MARGIN, y + 35),
            "Associated image not found in inventory",
            fill="red",
            font=small_font
        )
        continue

    with Image.open(image_path) as img:
        original = img.convert("RGB")

    with Image.open(mask_path) as mask:
        mask = mask.convert("L")

    # Convert nonzero pixels to white for visualization.
    binary = mask.point(lambda p: 255 if p > 0 else 0)

    # Create red overlay on original image.
    resized_original = original.copy()
    resized_binary = binary.resize(
        original.size,
        Image.Resampling.NEAREST
    )

    red_layer = Image.new("RGB", original.size, (255, 0, 0))
    overlay = Image.composite(
        Image.blend(original, red_layer, 0.45),
        original,
        resized_binary
    )

    panels = [
        ("Original", original),
        ("Mask (nonzero = white)", binary.convert("RGB")),
        ("Overlay", overlay)
    ]

    for panel_index, (label, panel) in enumerate(panels):

        x = LEFT_MARGIN + panel_index * THUMB_WIDTH

        panel.thumbnail(
            (THUMB_WIDTH - 20, THUMB_HEIGHT - 35)
        )

        sheet.paste(panel, (x, y + 35))

        draw.text(
            (x, y + 270),
            label,
            fill="black",
            font=small_font
        )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
sheet.save(OUTPUT_FILE, quality=95)

print("EXCEPTION INSPECTION COMPLETED")
print(f"Samples inspected: {len(exceptions)}")
print(f"Output saved to:\n{OUTPUT_FILE}")
