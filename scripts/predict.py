"""Run full-volume BraTS inference and save the middle axial overlay."""

from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from monai.inferers import sliding_window_inference
from monai.transforms import EnsureChannelFirst, LoadImage, NormalizeIntensity

if __package__:
    from .dataset import MODALITIES, PATCH_SIZE, find_volume
    from .model import create_model
else:
    from dataset import MODALITIES, PATCH_SIZE, find_volume
    from model import create_model


def infer_volume(patient: Path, checkpoint: Path) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Return original FLAIR, filtered class labels, and the voxel-to-world affine."""
    paths = [find_volume(patient, modality) for modality in MODALITIES]
    volume = EnsureChannelFirst()(LoadImage(reader="NibabelReader")(paths))
    flair = volume[MODALITIES.index("flair")].numpy().copy()
    normalized = NormalizeIntensity(nonzero=True, channel_wise=True)(volume)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.to(device).eval()

    with torch.inference_mode():
        logits = sliding_window_inference(
            normalized.as_tensor().unsqueeze(0),
            roi_size=PATCH_SIZE,
            sw_batch_size=1,
            predictor=model,
            overlap=0.25,
            mode="gaussian",
            sw_device=device,
            device=torch.device("cpu"),
        )
        probabilities = logits.softmax(dim=1)
        labels = probabilities.argmax(dim=1, keepdim=True)
        confidence = probabilities.gather(1, labels)
        selected = (labels >= 1) & (labels <= 3) & (confidence > 0.5)
        # Label face-connected regions across all three tumor classes in 3D.
        components, _ = ndimage.label(selected[0, 0].numpy())
        keep = np.bincount(components.ravel()) >= 100
        keep[0] = False
        filtered = labels[0, 0].numpy().astype(np.uint8)
        filtered[~keep[components]] = 0

    print(f"Full-volume inference on {device}: {filtered.shape}", flush=True)
    return flair, filtered, volume.affine


def predict(*, evaluate: bool = False) -> np.ndarray:
    """Save the overlay and return its axial tumor mask in display orientation."""
    root = Path(__file__).resolve().parents[1]
    patient = root / "data" / "BraTS20_Training_369"
    checkpoint = root / "output" / "unet3d_best.pth"
    output = root / "output" / "3d_tumor_overlay.png"
    flair, labels, affine = infer_volume(patient, checkpoint)
    middle_z = flair.shape[-1] // 2
    flair_slice = flair[:, :, middle_z].T
    tumor = labels[:, :, middle_z].T > 0

    if evaluate:
        reference = LoadImage(reader="NibabelReader")(find_volume(patient, "seg"))
        if reference.shape != labels.shape or not torch.allclose(reference.affine, affine):
            raise ValueError("Reference mask and MRI must share the same voxel grid")
        truth = reference.numpy() > 0
        for name, mask, target in (
            ("Full volume", labels > 0, truth),
            ("Middle slice", tumor, truth[:, :, middle_z].T),
        ):
            hits = np.count_nonzero(mask & target)
            size = mask.sum() + target.sum()
            dice = 2 * hits / size if size else 1.0
            print(f"{name}: Dice {dice:.6f}, FP {mask.sum() - hits}, FN {target.sum() - hits}")

    overlay = np.zeros((*tumor.shape, 4), dtype=np.float32)
    overlay[tumor] = (1.0, 0.0, 0.0, 0.5)

    figure = Figure(figsize=(8, 4.4), layout="constrained")
    FigureCanvasAgg(figure)
    left, right = figure.subplots(1, 2)
    figure.suptitle(f"Middle axial slice (Z index {middle_z})")
    for axis in (left, right):
        axis.imshow(flair_slice, cmap="gray", origin="lower", interpolation="nearest")
        axis.set_axis_off()
    left.set_title("Original FLAIR")
    right.set_title("Predicted tumor overlay")
    right.imshow(overlay, origin="lower", interpolation="nearest")
    figure.savefig(output, dpi=160)

    print(f"Axial Z index {middle_z}, predicted tumor pixels: {tumor.sum()}")
    print(f"Saved {output}")
    return tumor


if __name__ == "__main__":
    predict()
