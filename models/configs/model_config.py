
from dataclasses import dataclass


@dataclass
class ModelConfig:
    """
    Configuration for our Enhanced AA-CLIP implementation.
    """

    # Pretrained CLIP backbone
    model_name: str = "ViT-L-14-336"
    image_size: int = 336
    patch_size: int = 14

    # CLIP feature dimensions
    visual_width: int = 1024
    text_width: int = 768
    embedding_dim: int = 768

    # Transformer architecture
    vision_layers: int = 24
    text_layers: int = 12

    # Enhancement modules
    adapter_reduction: int = 4
    adapter_scale: float = 0.1

    # Anomaly detection
    normal_prompt: str = "a normal industrial product"
    abnormal_prompt: str = "an industrial product with a defect"

    # Localization
    anomaly_map_size: int = 336

    # Runtime
    device: str = "cpu"


def get_model_config():
    """
    Return the default model configuration.
    """
    return ModelConfig()
