"""Run full-volume BraTS inference and save the middle axial overlay."""

import gc
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from monai.inferers import sliding_window_inference
from monai.transforms import EnsureChannelFirst, LoadImage, NormalizeIntensity

if __package__:
    from .dataset import MODALITIES, PATCH_SIZE, find_volume
    from .metrics import region_metrics
    from .model import create_model
    from .postprocess import remove_small_components
    from .provenance import write_sidecar
else:
    from dataset import MODALITIES, PATCH_SIZE, find_volume
    from metrics import region_metrics
    from model import create_model
    from postprocess import remove_small_components
    from provenance import write_sidecar


def infer_volume(patient: Path, model: torch.nn.Module) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Return original FLAIR, filtered class labels, and the voxel-to-world affine."""
    paths = [find_volume(patient, modality) for modality in MODALITIES]
    volume = EnsureChannelFirst()(LoadImage(reader="NibabelReader")(paths))
    flair = volume[MODALITIES.index("flair")].numpy().copy()
    normalized = NormalizeIntensity(nonzero=True, channel_wise=True)(volume)
    affine = volume.affine
    del volume

    device = next(model.parameters()).device

    with torch.inference_mode():
        gc.collect()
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
        del normalized
        # Threshold the winning class in slabs to avoid another full-volume float tensor.
        filtered = np.empty(flair.shape, dtype=np.uint8)
        for z in range(0, flair.shape[-1], 16):
            slab = slice(z, z + 16)
            confidence, labels = logits[0, :, :, :, slab].softmax(dim=0).max(dim=0)
            labels.masked_fill_(confidence <= 0.5, 0)
            filtered[:, :, slab] = labels.numpy()
        del logits
        filtered = remove_small_components(filtered, min_voxels=100)

    print(f"Full-volume inference on {device}: {filtered.shape}", flush=True)
    return flair, filtered, affine


def predict(*, evaluate: bool = False) -> np.ndarray:
    """Save the overlay and return its axial tumor mask in display orientation."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    root = Path(__file__).resolve().parents[1]
    patient = root / "data" / "BraTS20_Training_369"
    checkpoint = root / "output" / "unet3d_best.pth"
    output = root / "output" / "3d_tumor_overlay.png"
    device = torch.device("cpu")
    torch.set_num_threads(1)
    model = create_model()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    flair, labels, affine = infer_volume(patient, model.to(device).eval())
    # Fortran order keeps each axial plane contiguous for the cloud viewer.
    prediction_path = output.with_name("patient369_prediction.npy")
    np.save(prediction_path, np.asfortranarray(labels))
    middle_z = flair.shape[-1] // 2
    flair_slice = flair[:, :, middle_z].T
    tumor = labels[:, :, middle_z].T > 0

    if evaluate:
        reference = LoadImage(reader="NibabelReader")(find_volume(patient, "seg"))
        if reference.shape != labels.shape or not torch.allclose(reference.affine, affine):
            raise ValueError("Reference mask and MRI must share the same voxel grid")
        spacing = tuple(float(z) for z in reference.meta_dict.get("pixdim", [1, 1, 1])[:3]) \
            if hasattr(reference, "meta_dict") else (1.0, 1.0, 1.0)
        metrics = region_metrics(labels, reference.numpy(), spacing)
        for name, m in metrics.items():
            print(f"{name}: Dice {m['dice']:.4f} HD95 {m['hd95_mm']} "
                  f"precision {m['precision']:.4f} recall {m['recall']:.4f}")
        write_sidecar(output.with_name("prediction_provenance.json"),
                      case=patient.name, split_role="checkpoint_selection",
                      checkpoint=checkpoint, prediction=prediction_path,
                      postprocessing={"confidence_threshold": 0.5, "min_component_voxels": 100},
                      metrics=metrics)

    if not evaluate:
        write_sidecar(output.with_name("prediction_provenance.json"),
                      case=patient.name, split_role="checkpoint_selection",
                      checkpoint=checkpoint, prediction=prediction_path,
                      postprocessing={"confidence_threshold": 0.5, "min_component_voxels": 100},
                      metrics=None)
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
