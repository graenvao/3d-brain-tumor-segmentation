"""3D U-Net for four-modality BraTS segmentation."""

import torch
from monai.networks.nets import UNet


def create_model() -> UNet:
    """Build a U-Net that returns four class logits per voxel."""
    return UNet(
        spatial_dims=3,
        in_channels=4,
        out_channels=4,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
    )


def smoke_test() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model().to(device).eval()
    expected_shape = (1, 4, 128, 128, 128)
    with torch.inference_mode():
        patch = torch.randn(expected_shape, device=device)
        logits = model(patch)
    assert logits.shape == expected_shape, f"Unexpected output shape {logits.shape}"
    print(f"Forward pass on {device}: {tuple(patch.shape)} -> {tuple(logits.shape)}")


if __name__ == "__main__":
    smoke_test()
