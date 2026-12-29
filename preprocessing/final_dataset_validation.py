
import os
import json
from PIL import Image

datasets = {
    "MVTec AD": {
        "root": r"D:\Major Project\datasets\MVtec",
        "metadata": r"D:\Major Project\AA-CLIP_Official\dataset\metadata\MVTec\full-shot.jsonl",
    },
    "VisA": {
        "root": r"D:\Major Project\datasets\VisA",
        "metadata": r"D:\Major Project\AA-CLIP_Official\dataset\metadata\VisA\full-shot.jsonl",
    },
    "BTAD": {
        "root": r"D:\Major Project\datasets\BTAD\BTech_Dataset_transformed",
        "metadata": r"D:\Major Project\AA-CLIP_Official\dataset\metadata\BTAD\full-shot.jsonl",
    },
    "MPDD": {
        "root": r"D:\Major Project\datasets\MPDD",
        "metadata": r"D:\Major Project\AA-CLIP_Official\dataset\metadata\MPDD\full-shot.jsonl",
    },
}

print("=" * 65)
print("FINAL DATASET METADATA AND FILE VALIDATION")
print("=" * 65)

for dataset_name, config in datasets.items():

    normal = 0
    anomalous = 0
    missing_images = []
    missing_masks = []
    empty_masks = []
    errors = []

    with open(config["metadata"], "r") as file:
        records = [json.loads(line) for line in file if line.strip()]

    for item in records:

        image_path = os.path.join(
            config["root"], item["image_path"]
        )

        if item["label"] == 0:
            normal += 1
        else:
            anomalous += 1

        if not os.path.isfile(image_path):
            missing_images.append(item["image_path"])
            continue

        if item["label"] == 1:

            if not item.get("mask_path"):
                missing_masks.append(item["image_path"])
                continue

            mask_path = os.path.join(
                config["root"], item["mask_path"]
            )

            if not os.path.isfile(mask_path):
                missing_masks.append(item["mask_path"])
                continue

            try:
                with Image.open(mask_path) as mask_image:
                    mask_image.load()
                    if mask_image.convert("L").getbbox() is None:
                        empty_masks.append(item["image_path"])
            except Exception as error:
                errors.append((item["mask_path"], str(error)))

    print("\nDATASET:", dataset_name)
    print("Total records:", len(records))
    print("Normal records:", normal)
    print("Anomalous records:", anomalous)
    print("Missing images:", len(missing_images))
    print("Missing masks:", len(missing_masks))
    print("Empty anomaly masks:", len(empty_masks))
    print("Mask reading errors:", len(errors))

    if missing_images:
        print("Missing image examples:", missing_images[:5])

    if missing_masks:
        print("Missing mask examples:", missing_masks[:5])

    if empty_masks:
        print("Empty mask images:")
        for path in empty_masks:
            print(" ", path)

    if errors:
        print("Mask errors:", errors[:5])

print("\n" + "=" * 65)
print("FINAL VALIDATION COMPLETED")
print("=" * 65)
