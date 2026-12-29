
import sys
import torch

sys.path.insert(0, r"D:\Major Project\AA-CLIP_Official")

from dataset import BaseDataset
from dataset.constants import DATA_PATH

metadata_path = (
    r"D:\Major Project\AA-CLIP_Official"
    r"\dataset\metadata\MVTec\full-shot.jsonl"
)

dataset = BaseDataset(
    data_path=DATA_PATH["MVTec"],
    meta_path=metadata_path,
    img_size=518,
    text=True,
)

print("TRAINING AUGMENTATION TEST")
print("--------------------------")

for index in range(min(20, len(dataset))):
    sample = dataset[index]

    mask = sample["mask"]
    unique_values = torch.unique(mask)

    if not torch.all((mask == 0) | (mask == 1)):
        print("Non-binary mask found!")
        print("Image:", sample["file_name"])
        print("Unique values:", unique_values.tolist()[:20])
        break
else:
    print("All 20 tested masks are binary.")

print("\nAugmentation test completed.")
