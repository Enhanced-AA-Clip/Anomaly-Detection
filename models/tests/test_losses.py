
import torch

from models.losses.anomaly_losses import (
    FocalLoss,
    DiceLoss,
    SegmentationLoss,
    ImageClassificationLoss,
    OrthogonalRegularization
)

from models.modules.text_enhancement import TextEnhancement
from models.modules.visual_enhancement import VisualEnhancement


def main():

    torch.manual_seed(42)

    print("AA-CLIP LOSS FUNCTION TEST")
    print("--------------------------------")

    # Synthetic segmentation predictions.
    predictions = torch.sigmoid(
        torch.randn(2, 1, 64, 64)
    )

    targets = torch.randint(
        0, 2, (2, 1, 64, 64)
    ).float()

    # 1. Focal loss.
    focal = FocalLoss()
    focal_value = focal(predictions, targets)

    print("Focal loss:", focal_value.item())

    # 2. Dice loss.
    dice = DiceLoss()
    dice_value = dice(predictions, targets)

    print("Dice loss:", dice_value.item())

    # 3. Combined segmentation loss.
    segmentation = SegmentationLoss()
    segmentation_values = segmentation(
        predictions,
        targets
    )

    print(
        "Combined segmentation loss:",
        segmentation_values["total"].item()
    )

    # 4. Image classification loss.
    logits = torch.randn(2, 2)
    labels = torch.tensor([0, 1])

    classification = ImageClassificationLoss()
    classification_value = classification(
        logits,
        labels
    )

    print(
        "Image classification loss:",
        classification_value.item()
    )

    # 5. Orthogonal regularization.
    text_module = TextEnhancement()
    visual_module = VisualEnhancement()

    orthogonal = OrthogonalRegularization()

    text_regularization = orthogonal(text_module)
    visual_regularization = orthogonal(visual_module)

    print(
        "Text orthogonal regularization:",
        text_regularization.item()
    )

    print(
        "Visual orthogonal regularization:",
        visual_regularization.item()
    )

    # Validate all results.
    values = [
        focal_value,
        dice_value,
        segmentation_values["total"],
        classification_value,
        text_regularization,
        visual_regularization
    ]

    assert all(torch.isfinite(v).all() for v in values)

    assert focal_value.item() >= 0
    assert dice_value.item() >= 0
    assert segmentation_values["total"].item() >= 0

    print("\nALL LOSS FUNCTION TESTS PASSED")


if __name__ == "__main__":
    main()
