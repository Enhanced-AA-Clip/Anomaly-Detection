
import sys
import torch

sys.path.insert(0, r"D:\Major Project\AA-CLIP_Official")

from dataset import BaseSingleClassDataset
from dataset.constants import DATA_PATH

metadata_path = (
    r"D:\Major Project\AA-CLIP_Official"
    r"\dataset\metadata\BTAD\full-shot.jsonl"
)

print("Testing BTAD evaluation loader...")

total_records = 0
total_normal = 0
total_anomalous = 0
empty_anomaly_masks = []
errors = []

for category in ["01", "02", "03"]:

    dataset = BaseSingleClassDataset(
        data_path=DATA_PATH["BTAD"],
        meta_path=metadata_path,
        img_size=518,
        class_name=category,
    )

    print("\nCategory:", category)
    print("Records:", len(dataset))

    for index in range(len(dataset)):
        try:
            sample = dataset[index]

            label = int(sample["label"])
            nonzero = int(torch.count_nonzero(sample["mask"]))

            total_records += 1

            if label == 0:
                total_normal += 1
            else:
                total_anomalous += 1

                if nonzero == 0:
                    empty_anomaly_masks.append(sample["file_name"])

        except Exception as error:
            errors.append((category, index, str(error)))

print("\nBTAD EVALUATION LOADER AUDIT")
print("Total records:", total_records)
print("Normal records:", total_normal)
print("Anomalous records:", total_anomalous)
print("Empty anomalous masks:", len(empty_anomaly_masks))
print("Loading errors:", len(errors))

if errors:
    print("\nFirst errors:")
    for error in errors[:5]:
        print(error)

print("\nEmpty anomaly mask files:")
for path in empty_anomaly_masks:
    print(path)

print("\nEvaluation loader test completed.")
