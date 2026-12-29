
import sys
import torch

sys.path.insert(0, r"D:\Major Project\AA-CLIP_Official")

from dataset import BaseDataset
from dataset.constants import DATA_PATH


def test_dataset(dataset_name, metadata_path):
    print("\nTesting:", dataset_name)

    dataset = BaseDataset(
        data_path=DATA_PATH[dataset_name],
        meta_path=metadata_path,
        img_size=518,
        text=True,
    )

    normal_count = 0
    valid_anomaly_count = 0
    invalid_anomaly_count = 0

    for i in range(len(dataset)):
        sample = dataset[i]

        label = int(sample["label"].item())
        mask_valid = bool(sample["mask_valid"].item())

        if label == 0:
            normal_count += 1
            assert mask_valid, "Normal image incorrectly marked invalid"

        elif mask_valid:
            valid_anomaly_count += 1

        else:
            invalid_anomaly_count += 1

    print("Total records:", len(dataset))
    print("Normal images:", normal_count)
    print("Valid anomalous masks:", valid_anomaly_count)
    print("Invalid anomalous masks:", invalid_anomaly_count)
    print("Test passed.")


if __name__ == "__main__":
    test_dataset(
        "BTAD",
        r"D:\Major Project\AA-CLIP_Official\dataset\metadata\BTAD\full-shot.jsonl",
    )
