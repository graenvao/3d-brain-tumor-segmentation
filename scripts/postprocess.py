"""Post-processing shared by prediction and tests."""
from __future__ import annotations
import numpy as np
from scipy import ndimage

def remove_small_components(labels: np.ndarray, min_voxels: int = 100) -> np.ndarray:
    if min_voxels < 1:
        raise ValueError("min_voxels must be >= 1")
    out = np.array(labels, copy=True)
    components, _ = ndimage.label(out != 0)
    if components.max() == 0:
        return out
    keep = np.bincount(components.ravel()) >= min_voxels
    keep[0] = False
    out[~keep[components]] = 0
    return out

def threshold_labels(probabilities: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """probabilities: (classes, ...) -> argmax labels, background at/below threshold."""
    probs = np.asarray(probabilities)
    if probs.ndim < 2:
        raise ValueError("Expected (classes, ...) probability array")
    labels = probs.argmax(axis=0)
    confidence = probs.max(axis=0)
    return np.where(confidence <= threshold, 0, labels).astype(np.uint8)
