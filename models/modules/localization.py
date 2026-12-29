
import torch
import torch.nn as nn
import torch.nn.functional as F


class AnomalyLocalization(nn.Module):
    """
    Converts patch-level visual features and normal/abnormal
    text features into anomaly localization maps.
    """

    def __init__(self, image_size=336, patch_size=14):
        super().__init__()

        self.image_size = image_size
        self.patch_size = patch_size

        if image_size % patch_size != 0:
            raise ValueError(
                "Image size must be divisible by patch size."
            )

        self.grid_size = image_size // patch_size

    def calculate_similarity(self, patch_features, text_features):
        """
        Calculate cosine similarity between image patches
        and normal/abnormal text embeddings.

        patch_features: [B, N, D]
        text_features:  [2, D]
        """

        patch_features = F.normalize(patch_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)

        similarity = torch.matmul(
            patch_features,
            text_features.T
        )

        return similarity

    def generate_anomaly_map(self, patch_features, text_features):
        """
        Generate an anomaly map from patch-level similarities.
        """

        batch_size, num_patches, _ = patch_features.shape

        expected_patches = self.grid_size ** 2

        if num_patches != expected_patches:
            raise ValueError(
                f"Expected {expected_patches} patches, "
                f"but received {num_patches}."
            )

        similarity = self.calculate_similarity(
            patch_features,
            text_features
        )

        probabilities = torch.softmax(
            similarity * 100.0,
            dim=-1
        )

        anomaly_scores = (
            probabilities[:, :, 1]
            + 1.0
            - probabilities[:, :, 0]
        ) / 2.0

        anomaly_map = anomaly_scores.reshape(
            batch_size,
            1,
            self.grid_size,
            self.grid_size
        )

        anomaly_map = F.interpolate(
            anomaly_map,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False
        )

        return anomaly_map

    def forward(self, patch_features, text_features):
        return self.generate_anomaly_map(
            patch_features,
            text_features
        )
