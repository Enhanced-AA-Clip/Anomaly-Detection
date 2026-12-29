
import torch
import torch.nn as nn


class SimpleAdapter(nn.Module):
    """
    Original AA-CLIP text adapter:
    Linear layer followed by LeakyReLU.
    """

    def __init__(self, input_dim=768, output_dim=768):
        super().__init__()

        self.fc = nn.Sequential(
            nn.Linear(input_dim, output_dim, bias=False),
            nn.LeakyReLU()
        )

    def forward(self, x):
        return self.fc(x)


class SimpleProjection(nn.Module):
    """
    Projects adapted text features into the CLIP embedding space.
    """

    def __init__(self, input_dim=768, output_dim=768):
        super().__init__()

        self.fc = nn.Sequential(
            nn.Linear(input_dim, output_dim, bias=False),
            nn.LeakyReLU()
        )

    def forward(self, x):
        return self.fc(x)


class TextEnhancement(nn.Module):
    """
    AA-CLIP text enhancement module.

    Uses three text adapters and one final projection,
    following the original AA-CLIP architecture.
    """

    def __init__(
        self,
        text_dim=768,
        adaptation_depth=3
    ):
        super().__init__()

        self.adaptation_depth = adaptation_depth

        self.adapters = nn.ModuleList([
            SimpleAdapter(text_dim, text_dim)
            for _ in range(adaptation_depth)
        ])

        self.projection = SimpleProjection(
            text_dim,
            text_dim
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)

    def adapt_layer(self, features, layer_index):
        """
        Apply the adapter for a selected transformer layer.

        Residual blending is handled by the model wrapper.
        """

        if not 0 <= layer_index < self.adaptation_depth:
            raise IndexError(
                "Invalid text adapter layer index."
            )

        return self.adapters[layer_index](features)

    def project_features(self, features):
        """
        Project final text features.
        """

        return self.projection(features)

    def forward(self, features):
        """
        Apply the final text projection.
        """

        return self.project_features(features)
