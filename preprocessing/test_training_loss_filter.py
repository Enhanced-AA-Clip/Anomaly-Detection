
import sys
import types
import torch
import torch.nn.functional as F

# Bypass the optional debugging dependency.
sys.modules["ipdb"] = types.ModuleType("ipdb")

sys.path.insert(0, r"D:\Major Project\AA-CLIP_Official")

from forward_utils import calculate_seg_loss

print("TRAINING LOSS FILTER TEST")
print("-------------------------")

batch_size = 3
height = 32
width = 32

labels = torch.tensor([0, 1, 1], dtype=torch.long)

masks = torch.zeros(batch_size, 1, height, width)
masks[1, 0, 10:20, 10:20] = 1.0

# Normal and valid anomalous masks are included.
# The third anomalous image has an empty mask.
mask_valid = torch.tensor([True, True, False])

patch_preds = torch.rand(batch_size, 2, height, width)
patch_preds = torch.softmax(patch_preds, dim=1)

# Segmentation loss uses only valid masks.
segmentation_loss = calculate_seg_loss(
    patch_preds[mask_valid],
    masks[mask_valid],
)

# Classification loss uses all images.
classification_predictions = torch.randn(batch_size, 2)

classification_loss = F.cross_entropy(
    classification_predictions,
    labels,
)

total_loss = segmentation_loss + classification_loss

print("Total images:", batch_size)
print("Valid masks:", mask_valid.sum().item())
print("Invalid masks:", (~mask_valid).sum().item())
print("Segmentation loss:", segmentation_loss.item())
print("Classification loss:", classification_loss.item())
print("Total loss:", total_loss.item())

assert torch.isfinite(segmentation_loss)
assert torch.isfinite(classification_loss)
assert torch.isfinite(total_loss)

print("\nAll loss-filtering checks passed.")
