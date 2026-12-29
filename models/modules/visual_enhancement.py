
import torch
import torch.nn as nn


class SimpleAdapter(nn.Module):
    """AA-CLIP visual adapter."""

    def __init__(self, input_dim=1024, output_dim=1024):
        super().__init__()

        self.fc = nn.Sequential(
            nn.Linear(input_dim, output_dim, bias=False),
            nn.LeakyReLU()
        )

    def forward(self, x):
        return self.fc(x)


class SimpleProjection(nn.Module):
    """Linear projection into CLIP embedding space."""

    def __init__(self, input_dim=1024, output_dim=768):
        super().__init__()

        self.fc = nn.Linear(
            input_dim,
            output_dim,
            bias=False
        )

    def forward(self, x):
        return self.fc(x)


class VisualEnhancement(nn.Module):

    def __init__(
        self,
        visual_dim=1024,
        embedding_dim=768,
        adaptation_depth=6,
        feature_layers=(6, 12, 18, 24)
    ):
        super().__init__()

        self.adaptation_depth = adaptation_depth
        self.feature_layers = tuple(feature_layers)

        self.adapters = nn.ModuleList([
            SimpleAdapter(visual_dim, visual_dim)
            for _ in range(adaptation_depth)
        ])

        self.segmentation_projections = nn.ModuleList([
            SimpleProjection(visual_dim, embedding_dim)
            for _ in self.feature_layers
        ])

        self.detection_projection = SimpleProjection(
            visual_dim,
            embedding_dim
        )

        self._initialize_weights()

    def _initialize_weights(self):

        for module in self.modules():

            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)

    def initialize_from_clip(self, clip_projection):
        """
        Initialize projection layers using pretrained
        CLIP visual projection weights.

        OpenCLIP projection shape:
            [visual_dim, embedding_dim]

        PyTorch Linear weight shape:
            [embedding_dim, visual_dim]
        """

        if clip_projection.ndim != 2:
            raise ValueError("Invalid CLIP projection dimensions.")

        expected_shape = (
            self.segmentation_projections[0].fc.weight.shape
        )

        if tuple(clip_projection.T.shape) != tuple(expected_shape):
            raise ValueError(
                "CLIP projection shape mismatch. "
                f"Expected {expected_shape}, "
                f"received {tuple(clip_projection.T.shape)}."
            )

        with torch.no_grad():

            for projection in self.segmentation_projections:

                projection.fc.weight.copy_(
                    clip_projection.T
                )

            self.detection_projection.fc.weight.copy_(
                clip_projection.T
            )

        print("Visual projections initialized from pretrained CLIP.")

    def adapt_layer(self, features, layer_index):

        if not 0 <= layer_index < self.adaptation_depth:
            raise IndexError("Invalid visual adapter layer index.")

        return self.adapters[layer_index](features)

    def project_segmentation_features(self, features, layer_index):

        if not 0 <= layer_index < len(self.segmentation_projections):
            raise IndexError("Invalid segmentation projection index.")

        return self.segmentation_projections[layer_index](features)

    def project_detection_features(self, features):

        return self.detection_projection(features)
