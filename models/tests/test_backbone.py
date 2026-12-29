
import torch
import open_clip

from models.backbone import load_pretrained_backbone


def main():
    print("BACKBONE FEATURE EXTRACTION TEST")
    print("--------------------------------")

    model = load_pretrained_backbone(device="cpu")

    preprocess = open_clip.image_transform(
        image_size=336,
        is_train=False
    )

    # Create a test image tensor
    image = torch.randn(1, 3, 336, 336)

    # Tokenize test prompts
    tokenizer = open_clip.get_tokenizer("ViT-L-14-336")

    texts = tokenizer([
        "a normal industrial product",
        "an industrial product with a defect"
    ])

    with torch.no_grad():
        image_features = model.encode_image(image)
        text_features = model.encode_text(texts)

    print("\nImage feature shape:", image_features.shape)
    print("Text feature shape:", text_features.shape)

    assert image_features.shape == (1, 768)
    assert text_features.shape == (2, 768)

    print("\nFEATURE EXTRACTION TEST PASSED")


if __name__ == "__main__":
    main()
