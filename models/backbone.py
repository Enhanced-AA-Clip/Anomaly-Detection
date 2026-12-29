
from pathlib import Path
import gc

import torch
import open_clip


MODEL_NAME = "ViT-L-14-336"

CHECKPOINT_PATH = (
    Path(__file__).parent
    / "weights"
    / "ViT-L-14-336px.pt"
)


def load_pretrained_backbone(device="cpu"):
    """
    Load pretrained CLIP ViT-L/14 weights
    into our own model implementation.
    """

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    print("Creating CLIP ViT-L/14 architecture...")

    model = open_clip.create_model(
        MODEL_NAME,
        pretrained=None,
        load_weights=False,
        precision="fp32",
        device=device,
        force_quick_gelu=True
    )

    print("Loading pretrained CLIP checkpoint...")

    checkpoint = torch.jit.load(
        str(CHECKPOINT_PATH),
        map_location="cpu"
    )

    state_dict = checkpoint.state_dict()

    for key in (
        "input_resolution",
        "context_length",
        "vocab_size"
    ):
        state_dict.pop(key, None)

    print("Applying pretrained weights...")

    model.load_state_dict(
        state_dict,
        strict=True
    )

    del state_dict
    del checkpoint
    gc.collect()

    model.eval()

    print("Pretrained backbone loaded successfully.")
    print("Architecture:", MODEL_NAME)
    print("Native resolution: 336 x 336")
    print("Vision transformer blocks: 24")
    print("Text transformer blocks: 12")
    print("Device:", device)

    return model
