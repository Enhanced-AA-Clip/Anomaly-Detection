
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal loss for pixel-level anomaly segmentation."""

    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, predictions, targets):
        predictions = predictions.float().clamp(
            min=1e-6,
            max=1.0 - 1e-6
        )
        targets = targets.float()

        if predictions.shape != targets.shape:
            raise ValueError(
                f"Shape mismatch: predictions {predictions.shape}, "
                f"targets {targets.shape}"
            )

        bce = F.binary_cross_entropy(
            predictions, targets, reduction="none"
        )

        pt = torch.exp(-bce)

        alpha_factor = (
            self.alpha * targets
            + (1.0 - self.alpha) * (1.0 - targets)
        )

        return (
            alpha_factor
            * (1.0 - pt).pow(self.gamma)
            * bce
        ).mean()


class DiceLoss(nn.Module):
    """Dice loss with smoothing for empty masks."""

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, predictions, targets):
        predictions = predictions.float()
        targets = targets.float()

        if predictions.shape != targets.shape:
            raise ValueError(
                f"Shape mismatch: predictions {predictions.shape}, "
                f"targets {targets.shape}"
            )

        predictions = predictions.reshape(
            predictions.shape[0], -1
        )
        targets = targets.reshape(
            targets.shape[0], -1
        )

        intersection = (predictions * targets).sum(dim=1)

        denominator = (
            predictions.sum(dim=1)
            + targets.sum(dim=1)
        )

        dice_score = (
            2.0 * intersection + self.smooth
        ) / (denominator + self.smooth)

        return (1.0 - dice_score).mean()


class SegmentationLoss(nn.Module):
    """Combined focal and Dice segmentation loss."""

    def __init__(self, focal_weight=1.0, dice_weight=1.0):
        super().__init__()

        self.focal = FocalLoss()
        self.dice = DiceLoss()

        self.focal_weight = focal_weight
        self.dice_weight = dice_weight

    def forward(self, predictions, targets):
        focal_loss = self.focal(predictions, targets)
        dice_loss = self.dice(predictions, targets)

        total_loss = (
            self.focal_weight * focal_loss
            + self.dice_weight * dice_loss
        )

        return {
            "total": total_loss,
            "focal": focal_loss,
            "dice": dice_loss
        }


class ImageClassificationLoss(nn.Module):
    """Cross-entropy loss: 0 = normal, 1 = anomalous."""

    def __init__(self):
        super().__init__()
        self.loss = nn.CrossEntropyLoss()

    def forward(self, logits, labels):
        return self.loss(logits, labels.long())


class OrthogonalRegularization(nn.Module):
    """Orthogonality regularization for linear adapter weights."""

    def forward(self, module):
        regularization = None
        count = 0

        for layer in module.modules():
            if not isinstance(layer, nn.Linear):
                continue

            weight = layer.weight.float()

            if weight.ndim != 2:
                continue

            rows = weight.shape[0]

            if rows > weight.shape[1]:
                continue

            gram_matrix = weight @ weight.transpose(0, 1)

            identity = torch.eye(
                rows,
                device=weight.device,
                dtype=weight.dtype
            )

            loss = (gram_matrix - identity).pow(2).mean()

            regularization = (
                loss if regularization is None
                else regularization + loss
            )
            count += 1

        if regularization is None:
            parameter = next(module.parameters(), None)

            if parameter is not None:
                return parameter.new_zeros(())

            return torch.tensor(0.0)

        return regularization / count
