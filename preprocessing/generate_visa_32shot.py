
import json
import random
from pathlib import Path
from collections import defaultdict

# Project paths
dataset_root = Path(r"D:\Major Project\datasets\VisA")
metadata_dir = Path(
    r"D:\Major Project\AA-CLIP_Official\dataset\metadata\VisA"
)

source_file = metadata_dir / "full-shot.jsonl"
output_file = metadata_dir / "32-shot.jsonl"

# Reproducible random selection
random.seed(42)

# Read original metadata
records_by_category = defaultdict(lambda: {0: [], 1: []})

with source_file.open("r", encoding="utf-8") as file:
    for line in file:
        record = json.loads(line)
        category = record["class_name"]
        label = record["label"]
        records_by_category[category][label].append(record)

selected_records = []

# Select 16 normal and 16 anomalous images per category
for category in sorted(records_by_category):
    normal_records = records_by_category[category][0]
    anomaly_records = records_by_category[category][1]

    if len(normal_records) < 16 or len(anomaly_records) < 16:
        raise ValueError(
            f"Not enough images in {category}: "
            f"normal={len(normal_records)}, "
            f"anomalous={len(anomaly_records)}"
        )

    selected_normal = random.sample(normal_records, 16)
    selected_anomaly = random.sample(anomaly_records, 16)

    # Verify selected image and mask paths
    for record in selected_normal + selected_anomaly:
        image_path = dataset_root / record["image_path"]
        if not image_path.is_file():
            raise FileNotFoundError(f"Image missing: {image_path}")

        if record["label"] == 1:
            if "mask_path" not in record:
                raise ValueError(f"Missing mask_path: {record}")

            mask_path = dataset_root / record["mask_path"]
            if not mask_path.is_file():
                raise FileNotFoundError(f"Mask missing: {mask_path}")

    selected_records.extend(selected_normal)
    selected_records.extend(selected_anomaly)

# Write new metadata without modifying full-shot.jsonl
with output_file.open("w", encoding="utf-8", newline="\n") as file:
    for record in selected_records:
        file.write(json.dumps(record) + "\n")

# Final checks
print("32-shot metadata generated successfully.")
print("Categories:", len(records_by_category))
print("Total records:", len(selected_records))
print("Normal records:", sum(r["label"] == 0 for r in selected_records))
print("Anomalous records:", sum(r["label"] == 1 for r in selected_records))
print("Output:", output_file)
print("Random seed: 42")
