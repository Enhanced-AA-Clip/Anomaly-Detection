
import csv
from pathlib import Path
from collections import Counter, defaultdict

from PIL import Image


# --------------------------------------------------
# PATHS
# --------------------------------------------------

WORKSPACE = Path(r"D:\Major Project\Enhanced_AA_CLIP_Local")

MASK_INVENTORY = (
    WORKSPACE
    / "data_analysis"
    / "results"
    / "mask_inventory.csv"
)

OUTPUT_DIR = (
    WORKSPACE
    / "preprocessing"
    / "reports"
)

OUTPUT_FILE = OUTPUT_DIR / "mask_pixel_audit.csv"


# --------------------------------------------------
# CHECK INPUT FILE
# --------------------------------------------------

if not MASK_INVENTORY.exists():
    raise FileNotFoundError(
        f"Mask inventory not found: {MASK_INVENTORY}"
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# DATASET STATISTICS
# --------------------------------------------------

dataset_stats = defaultdict(lambda: {
    "total": 0,
    "nonempty": 0,
    "empty": 0,
    "errors": 0,
    "max_values": Counter(),
    "unique_value_counts": Counter()
})

audit_records = []
empty_mask_paths = []


# --------------------------------------------------
# AUDIT MASKS
# --------------------------------------------------

with open(
    MASK_INVENTORY,
    "r",
    newline="",
    encoding="utf-8-sig"
) as csv_file:

    reader = csv.DictReader(csv_file)

    required_columns = {
        "dataset",
        "category",
        "mask_path"
    }

    if not required_columns.issubset(reader.fieldnames or []):
        raise ValueError(
            "Mask inventory is missing required columns. "
            f"Found: {reader.fieldnames}"
        )

    rows = list(reader)
    total_masks = len(rows)

    print(f"Total masks to audit: {total_masks}")
    print("Starting mask pixel audit...\n")

    for index, row in enumerate(rows, start=1):

        dataset = row["dataset"].strip()
        category = row["category"].strip()
        mask_path_text = row["mask_path"].strip()

        stats = dataset_stats[dataset]
        stats["total"] += 1

        record = {
            "dataset": dataset,
            "category": category,
            "mask_path": mask_path_text,
            "width": "",
            "height": "",
            "minimum_pixel": "",
            "maximum_pixel": "",
            "nonzero_pixels": "",
            "total_pixels": "",
            "defect_coverage_percent": "",
            "unique_pixel_values": "",
            "status": ""
        }

        try:

            if not mask_path_text:
                raise ValueError("Mask path is empty")

            mask_path = Path(mask_path_text)

            if not mask_path.is_file():
                raise FileNotFoundError(
                    f"Mask file does not exist: {mask_path}"
                )

            with Image.open(mask_path) as mask:

                mask.load()

                # Convert mask to grayscale.
                mask = mask.convert("L")

                width, height = mask.size

                histogram = mask.histogram()

                # Find maximum pixel value.
                maximum = max(
                    (
                        pixel_value
                        for pixel_value, count
                        in enumerate(histogram)
                        if count > 0
                    ),
                    default=0
                )

                # Find minimum pixel value.
                minimum = next(
                    (
                        pixel_value
                        for pixel_value, count
                        in enumerate(histogram)
                        if count > 0
                    ),
                    0
                )

                total_pixels = width * height

                # Count pixels greater than zero.
                nonzero_pixels = sum(histogram[1:])

                # Calculate defect coverage.
                coverage = (
                    nonzero_pixels / total_pixels
                ) * 100 if total_pixels else 0

                # Count unique pixel values.
                unique_values = sum(
                    1 for count in histogram if count > 0
                )

                # ----------------------------------
                # CLASSIFY MASK
                # ----------------------------------

                if nonzero_pixels > 0:

                    stats["nonempty"] += 1
                    status = "OK"

                else:

                    stats["empty"] += 1
                    status = "EMPTY_MASK"

                    empty_mask_paths.append({
                        "dataset": dataset,
                        "category": category,
                        "mask_path": mask_path_text
                    })

                # Update statistics.
                stats["max_values"][maximum] += 1

                stats["unique_value_counts"][
                    unique_values
                ] += 1

                # Save mask information.
                record.update({
                    "width": width,
                    "height": height,
                    "minimum_pixel": minimum,
                    "maximum_pixel": maximum,
                    "nonzero_pixels": nonzero_pixels,
                    "total_pixels": total_pixels,
                    "defect_coverage_percent": round(
                        coverage, 6
                    ),
                    "unique_pixel_values": unique_values,
                    "status": status
                })

        except Exception as error:

            stats["errors"] += 1

            record["status"] = (
                f"ERROR: {type(error).__name__}: {error}"
            )

        audit_records.append(record)

        if index % 100 == 0 or index == total_masks:

            print(
                f"Processed {index}/{total_masks} masks"
            )


# --------------------------------------------------
# SAVE DETAILED CSV REPORT
# --------------------------------------------------

fieldnames = [
    "dataset",
    "category",
    "mask_path",
    "width",
    "height",
    "minimum_pixel",
    "maximum_pixel",
    "nonzero_pixels",
    "total_pixels",
    "defect_coverage_percent",
    "unique_pixel_values",
    "status"
]

with open(
    OUTPUT_FILE,
    "w",
    newline="",
    encoding="utf-8-sig"
) as output_file:

    writer = csv.DictWriter(
        output_file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(audit_records)


# --------------------------------------------------
# PRINT DATASET SUMMARY
# --------------------------------------------------

print("\n" + "=" * 55)
print("MASK AUDIT SUMMARY")
print("=" * 55)

grand_total = 0
grand_nonempty = 0
grand_empty = 0
grand_errors = 0

for dataset, stats in dataset_stats.items():

    print(f"\nDataset: {dataset}")
    print(f"Total masks: {stats['total']}")
    print(f"Nonempty masks: {stats['nonempty']}")
    print(f"Empty masks: {stats['empty']}")
    print(f"Errors: {stats['errors']}")

    print(
        "Maximum pixel value distribution:",
        dict(sorted(stats["max_values"].items()))
    )

    print(
        "Unique pixel-value counts:",
        dict(sorted(stats["unique_value_counts"].items()))
    )

    grand_total += stats["total"]
    grand_nonempty += stats["nonempty"]
    grand_empty += stats["empty"]
    grand_errors += stats["errors"]


# --------------------------------------------------
# OVERALL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 55)
print("OVERALL SUMMARY")
print("=" * 55)

print(f"Total masks: {grand_total}")
print(f"Nonempty masks: {grand_nonempty}")
print(f"Empty masks: {grand_empty}")
print(f"Errors: {grand_errors}")


# --------------------------------------------------
# DISPLAY EMPTY MASK DETAILS
# --------------------------------------------------

print("\n" + "=" * 55)
print("EMPTY MASK DETAILS")
print("=" * 55)

if empty_mask_paths:

    for item in empty_mask_paths:

        print(f"\nDataset: {item['dataset']}")
        print(f"Category: {item['category']}")
        print(f"Mask: {item['mask_path']}")

else:

    print("No empty masks found.")


# --------------------------------------------------
# FINAL OUTPUT
# --------------------------------------------------

print("\nDetailed report saved to:")
print(OUTPUT_FILE)

print("\nMASK AUDIT COMPLETED")
