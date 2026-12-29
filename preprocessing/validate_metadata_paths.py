
import json
from pathlib import Path

DATASETS = {
    "MVTec": {
        "root": Path(r"D:\Major Project\datasets\MVtec"),
        "metadata": Path(
            r"D:\Major Project\AA-CLIP_Official\dataset\metadata\MVTec\full-shot.jsonl"
        ),
    },
    "VisA": {
        "root": Path(r"D:\Major Project\datasets\VisA"),
        "metadata": Path(
            r"D:\Major Project\AA-CLIP_Official\dataset\metadata\VisA\full-shot.jsonl"
        ),
    },
    "VisA_32shot": {
        "root": Path(r"D:\Major Project\datasets\VisA"),
        "metadata": Path(
            r"D:\Major Project\AA-CLIP_Official\dataset\metadata\VisA\32-shot.jsonl"
        ),
    },
    "BTAD": {
        "root": Path(
            r"D:\Major Project\datasets\BTAD\BTech_Dataset_transformed"
        ),
        "metadata": Path(
            r"D:\Major Project\AA-CLIP_Official\dataset\metadata\BTAD\full-shot.jsonl"
        ),
    },
    "MPDD": {
        "root": Path(r"D:\Major Project\datasets\MPDD"),
        "metadata": Path(
            r"D:\Major Project\AA-CLIP_Official\dataset\metadata\MPDD\full-shot.jsonl"
        ),
    },
}


def validate_dataset(name, root, metadata):
    print(f"\n{'=' * 55}")
    print(f"DATASET: {name}")
    print(f"{'=' * 55}")

    if not metadata.exists():
        print("ERROR: Metadata file not found:", metadata)
        return

    total = 0
    normal = 0
    anomalous = 0
    missing_images = 0
    missing_masks = 0
    anomalies_without_mask = 0

    with metadata.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue

            record = json.loads(line)
            total += 1

            image_path = root / record["image_path"]

            if not image_path.is_file():
                missing_images += 1

            label = int(float(record["label"]))

            if label == 0:
                normal += 1

            elif label == 1:
                anomalous += 1

                mask_value = record.get("mask_path")

                if not mask_value:
                    anomalies_without_mask += 1
                elif not (root / mask_value).is_file():
                    missing_masks += 1

            else:
                print(
                    f"WARNING: Unexpected label at line {line_number}: "
                    f"{record['label']}"
                )

    print("Total records:", total)
    print("Normal records:", normal)
    print("Anomalous records:", anomalous)
    print("Missing images:", missing_images)
    print("Missing anomaly masks:", missing_masks)
    print("Anomalies without mask paths:", anomalies_without_mask)

    if (
        missing_images == 0
        and missing_masks == 0
        and anomalies_without_mask == 0
    ):
        print("RESULT: PATH VALIDATION PASSED")
    else:
        print("RESULT: ISSUES FOUND - INVESTIGATION REQUIRED")


if __name__ == "__main__":
    for name, config in DATASETS.items():
        validate_dataset(
            name,
            config["root"],
            config["metadata"]
        )

    print("\nMETADATA VALIDATION FINISHED")
