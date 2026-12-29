
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.backbone import load_pretrained_backbone
from models.configs.model_config import get_model_config
from models.modules.text_enhancement import TextEnhancement
from models.modules.visual_enhancement import VisualEnhancement
from models.modules.localization import AnomalyLocalization


class EnhancedAAClip(nn.Module):
    """
    AA-CLIP baseline implementation.

    Components:
        1. Pretrained CLIP ViT-L/14 backbone.
        2. Anomaly-aware text enhancement.
        3. Visual feature enhancement.
        4. Patch-level anomaly localization.
        5. Two-stage training configuration.

    Stage 1:
        Train text enhancement.

    Stage 2:
        Train visual enhancement.

    The pretrained CLIP backbone remains frozen.
    """

    def __init__(self, device="cpu"):

        super().__init__()

        self.config = get_model_config()
        self.device_name = device

        # --------------------------------------------------
        # 1. PRETRAINED CLIP BACKBONE
        # --------------------------------------------------

        self.clip = load_pretrained_backbone(
            device=device
        )

        # --------------------------------------------------
        # 2. TEXT ENHANCEMENT
        # --------------------------------------------------

        self.text_enhancement = TextEnhancement(
            text_dim=self.config.text_width,
            adaptation_depth=3
        )

        # --------------------------------------------------
        # 3. VISUAL ENHANCEMENT
        # --------------------------------------------------

        self.visual_enhancement = VisualEnhancement(
            visual_dim=self.config.visual_width,
            embedding_dim=self.config.embedding_dim,
            adaptation_depth=6,
            feature_layers=(6, 12, 18, 24)
        )

        # Visual adapters and projections use their
        # configured Xavier initialization.

        # --------------------------------------------------
        # 4. ANOMALY LOCALIZATION
        # --------------------------------------------------

        self.localization = AnomalyLocalization(
            image_size=self.config.image_size,
            patch_size=self.config.patch_size
        )

        # --------------------------------------------------
        # 5. ADAPTATION SETTINGS
        # --------------------------------------------------

        self.text_adapt_weight = 0.1
        self.image_adapt_weight = 0.1

        self.feature_layers = (6, 12, 18, 24)

        self.training_stage = None

        # Initially configure Stage 1.
        self.configure_training_stage(1)

        self.to(device)

        self.clip.eval()

    # ======================================================
    # TRAINING AND EVALUATION MODE
    # ======================================================

    def train(self, mode=True):
        """
        Keep the frozen CLIP backbone in evaluation mode.
        """

        super().train(mode)

        self.clip.eval()

        return self

    # ======================================================
    # NORM-PRESERVING RESIDUAL CONNECTION
    # ======================================================

    @staticmethod
    def norm_preserving_residual(
        original,
        adapted,
        weight
    ):

        original_norm = original.norm(
            dim=-1,
            keepdim=True
        ).clamp_min(1e-6)

        combined = original + weight * adapted

        combined_norm = combined.norm(
            dim=-1,
            keepdim=True
        ).clamp_min(1e-6)

        return combined * (
            original_norm / combined_norm
        )

    # ======================================================
    # TWO-STAGE TRAINING CONFIGURATION
    # ======================================================

    def configure_training_stage(self, stage):
        """
        Stage 1:
            Train text enhancement only.

        Stage 2:
            Train visual enhancement only.

        CLIP backbone remains frozen.
        """

        # Freeze CLIP backbone.
        for parameter in self.clip.parameters():
            parameter.requires_grad = False

        # Freeze text enhancement.
        for parameter in self.text_enhancement.parameters():
            parameter.requires_grad = False

        # Freeze visual enhancement.
        for parameter in self.visual_enhancement.parameters():
            parameter.requires_grad = False

        if stage == 1:

            for parameter in self.text_enhancement.parameters():
                parameter.requires_grad = True

        elif stage == 2:

            for parameter in self.visual_enhancement.parameters():
                parameter.requires_grad = True

        else:

            raise ValueError(
                "Invalid training stage. Use stage=1 or stage=2."
            )

        self.training_stage = stage

        self.clip.eval()

        print(f"\nTraining stage {stage} configured.")

        text_trainable = sum(
            p.numel()
            for p in self.text_enhancement.parameters()
            if p.requires_grad
        )

        visual_trainable = sum(
            p.numel()
            for p in self.visual_enhancement.parameters()
            if p.requires_grad
        )

        backbone_trainable = sum(
            p.numel()
            for p in self.clip.parameters()
            if p.requires_grad
        )

        print("Trainable CLIP parameters:", backbone_trainable)
        print("Trainable text parameters:", text_trainable)
        print("Trainable visual parameters:", visual_trainable)

    # ======================================================
    # TEXT ENCODER
    # ======================================================

    def encode_text(self, text_tokens):
        """
        Encode normal and abnormal text prompts.

        Input:
            text_tokens: [B, 77]

        Output:
            text_features: [B, 768]
        """

        model = self.clip

        x = model.token_embedding(text_tokens)

        x = x + model.positional_embedding.to(
            dtype=x.dtype,
            device=x.device
        )

        # Batch-first format: [B, 77, 768].
        for index, block in enumerate(
            model.transformer.resblocks
        ):

            x = block(
                x,
                attn_mask=model.attn_mask
            )

            if index < self.text_enhancement.adaptation_depth:

                adapted = self.text_enhancement.adapt_layer(
                    x,
                    index
                )

                x = self.norm_preserving_residual(
                    x,
                    adapted,
                    self.text_adapt_weight
                )

        x = model.ln_final(x)

        # Extract end-of-text token.
        eot_positions = text_tokens.argmax(dim=-1)

        x = x[
            torch.arange(
                x.shape[0],
                device=x.device
            ),
            eot_positions
        ]

        x = self.text_enhancement.project_features(x)

        return F.normalize(x, dim=-1)

    # ======================================================
    # VISUAL ENCODER
    # ======================================================

    def encode_image(self, images):
        """
        Extract patch features at layers:
            6, 12, 18 and 24.

        Input:
            images: [B, 3, 336, 336]

        Outputs:
            Four patch tensors: [B, 576, 768]
            Detection features: [B, 768]
        """

        visual = self.clip.visual

        # Patch embedding.
        x = visual.conv1(images)

        x = x.reshape(
            x.shape[0],
            x.shape[1],
            -1
        )

        x = x.permute(0, 2, 1)

        # Class token.
        class_embedding = visual.class_embedding.to(
            dtype=x.dtype,
            device=x.device
        )

        class_embedding = class_embedding + torch.zeros(
            x.shape[0],
            1,
            x.shape[-1],
            dtype=x.dtype,
            device=x.device
        )

        x = torch.cat(
            [class_embedding, x],
            dim=1
        )

        # Positional embeddings.
        x = x + visual.positional_embedding.to(
            dtype=x.dtype,
            device=x.device
        )

        x = visual.patch_dropout(x)
        x = visual.ln_pre(x)

        patch_features = []

        # Visual transformer.
        for index, block in enumerate(
            visual.transformer.resblocks
        ):

            x = block(x)

            layer_number = index + 1

            # Apply first six visual adapters.
            if layer_number <= self.visual_enhancement.adaptation_depth:

                adapted = self.visual_enhancement.adapt_layer(
                    x,
                    index
                )

                x = self.norm_preserving_residual(
                    x,
                    adapted,
                    self.image_adapt_weight
                )

            # Extract selected transformer layers.
            if layer_number in self.feature_layers:

                feature_index = self.feature_layers.index(
                    layer_number
                )

                projected = (
                    self.visual_enhancement
                    .project_segmentation_features(
                        x,
                        feature_index
                    )
                )

                # Remove class token.
                projected = projected[:, 1:, :]

                projected = F.normalize(
                    projected,
                    dim=-1
                )

                patch_features.append(projected)

        # Image-level detection features.
        x = visual.ln_post(x)

        detection_features = (
            self.visual_enhancement
            .project_detection_features(x)
        )

        detection_features = F.normalize(
            detection_features,
            dim=-1
        )

        detection_features = detection_features.mean(
            dim=1
        )

        detection_features = F.normalize(
            detection_features,
            dim=-1
        )

        return patch_features, detection_features

    # ======================================================
    # ANOMALY MAP GENERATION
    # ======================================================

    def predict_anomaly_map(
        self,
        patch_features,
        text_features
    ):

        anomaly_maps = []

        for features in patch_features:

            anomaly_map = self.localization(
                features,
                text_features
            )

            anomaly_maps.append(anomaly_map)

        return anomaly_maps

    # ======================================================
    # COMPLETE FORWARD PASS
    # ======================================================

    def forward(self, images, text_tokens):

        text_features = self.encode_text(text_tokens)

        patch_features, detection_features = (
            self.encode_image(images)
        )

        anomaly_maps = self.predict_anomaly_map(
            patch_features,
            text_features
        )

        return {
            "text_features": text_features,
            "patch_features": patch_features,
            "detection_features": detection_features,
            "anomaly_maps": anomaly_maps
        }
