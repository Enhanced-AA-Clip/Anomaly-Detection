
import torch
import open_clip

from models.enhanced_model import EnhancedAAClip


def main():

    torch.set_num_threads(2)

    print("ENHANCED AA-CLIP FORWARD TEST")
    print("--------------------------------")

    print("Loading model...")

    model = EnhancedAAClip(device="cpu")
    model.eval()

    tokenizer = open_clip.get_tokenizer("ViT-L-14-336")

    text_tokens = tokenizer([
        "a normal industrial product",
        "an industrial product with a defect"
    ])

    # One synthetic image for a lightweight mechanics test.
    images = torch.randn(1, 3, 336, 336)

    print("Running forward pass...")

    with torch.inference_mode():

        output = model(images, text_tokens)

    print("\n--- OUTPUT SHAPES ---")

    print(
        "Text features:",
        output["text_features"].shape
    )

    print(
        "Number of patch feature levels:",
        len(output["patch_features"])
    )

    for index, features in enumerate(output["patch_features"]):
        print(
            f"Patch level {index + 1}:",
            features.shape
        )

    print(
        "Detection features:",
        output["detection_features"].shape
    )

    for index, anomaly_map in enumerate(output["anomaly_maps"]):
        print(
            f"Anomaly map {index + 1}:",
            anomaly_map.shape
        )

        assert torch.isfinite(anomaly_map).all()

    assert output["text_features"].shape == (2, 768)

    assert len(output["patch_features"]) == 4

    assert output["detection_features"].shape == (1, 768)

    assert all(
        features.shape == (1, 576, 768)
        for features in output["patch_features"]
    )

    assert all(
        anomaly_map.shape == (1, 1, 336, 336)
        for anomaly_map in output["anomaly_maps"]
    )

    print("\nENHANCED AA-CLIP FORWARD TEST PASSED")


if __name__ == "__main__":
    main()
