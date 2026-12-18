"""Region metrics for BraTS labels. Pure numpy/scipy, synthetic-test friendly.

Label convention after remapping: 0 background, 1 necrotic/non-enhancing core,
2 edema, 3 enhancing tumor (original BraTS 4 is normalised to 3).
Regions: WT=(1,2,3), TC=(1,3), ET=(3).
Empty policy: both empty -> Dice/precision/recall 1.0, HD95 0.0.
Exactly one empty -> Dice 0.0, HD95 None (undefined, serialised as null).
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage

REGIONS = {"WT": (1, 2, 3), "TC": (1, 3), "ET": (3,)}

def normalise_labels(labels: np.ndarray) -> np.ndarray:
    arr = np.asarray(labels)
    if not np.issubdtype(arr.dtype, np.integer):
        if not np.all(np.equal(arr, np.floor(arr))):
            raise ValueError("Labels must be integers")
        arr = arr.astype(np.int64)
    arr = np.where(arr == 4, 3, arr)
    unknown = set(np.unique(arr).tolist()) - {0, 1, 2, 3}
    if unknown:
        raise ValueError(f"Unknown label values: {sorted(unknown)}")
    return arr

def _surface(mask: np.ndarray) -> np.ndarray:
    eroded = ndimage.binary_erosion(mask, border_value=0)
    return mask & ~eroded

def hd95(pred: np.ndarray, ref: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> float | None:
    if not pred.any() and not ref.any():
        return 0.0
    if not pred.any() or not ref.any():
        return None
    # Distance from every voxel to nearest surface voxel of the other mask.
    dt_ref = ndimage.distance_transform_edt(~_surface(ref), sampling=spacing)
    dt_pred = ndimage.distance_transform_edt(~_surface(pred), sampling=spacing)
    distances = np.concatenate([dt_ref[_surface(pred)], dt_pred[_surface(ref)]])
    return float(np.percentile(distances, 95))

def region_metrics(pred_labels, ref_labels, spacing=(1.0, 1.0, 1.0)) -> dict:
    pred = normalise_labels(pred_labels)
    ref = normalise_labels(ref_labels)
    if pred.shape != ref.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs ref {ref.shape}")
    spacing = tuple(float(s) for s in spacing)
    if len(spacing) != pred.ndim or any(s <= 0 for s in spacing):
        raise ValueError("Spacing must be positive and match volume dimensions")
    voxel_cm3 = float(np.prod(spacing)) / 1000.0
    out = {}
    for name, labels in REGIONS.items():
        p = np.isin(pred, labels)
        r = np.isin(ref, labels)
        tp = int(np.count_nonzero(p & r)); fp = int(np.count_nonzero(p & ~r))
        fn = int(np.count_nonzero(~p & r))
        if tp + fp + fn == 0:
            dice = precision = recall = 1.0
        else:
            dice = 2 * tp / (2 * tp + fp + fn)
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
        out[name] = {
            "dice": float(dice), "precision": float(precision), "recall": float(recall),
            "hd95_mm": hd95(p, r, spacing),
            "pred_volume_cm3": float(p.sum() * voxel_cm3),
            "ref_volume_cm3": float(r.sum() * voxel_cm3),
            "tp": tp, "fp": fp, "fn": fn,
        }
    return out
