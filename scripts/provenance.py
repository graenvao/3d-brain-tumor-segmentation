"""Prediction provenance sidecar: binds a saved prediction to its checkpoint/case.

The app only displays a metric when the sidecar exists AND the prediction file's
SHA-256 matches the sidecar. Otherwise the metric is stale/unverified.
"""
from __future__ import annotations
import hashlib, json
from pathlib import Path

REQUIRED = ("case", "split_role", "checkpoint_sha256", "prediction_sha256",
            "postprocessing", "label_convention")

def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def write_sidecar(path, *, case, split_role, checkpoint, prediction, postprocessing, metrics=None):
    record = {
        "case": case, "split_role": split_role,
        "checkpoint_sha256": sha256_file(checkpoint),
        "prediction_sha256": sha256_file(prediction),
        "postprocessing": postprocessing,
        "label_convention": "0 background, 1 core, 2 edema, 3 enhancing (BraTS 4 remapped)",
        "metrics": metrics,
    }
    Path(path).write_text(json.dumps(record, indent=2) + "\n")
    return record

def load_verified_sidecar(sidecar_path, prediction_path) -> dict | None:
    """Return record only if present, complete, and hash matches; else None."""
    try:
        record = json.loads(Path(sidecar_path).read_text())
        if any(k not in record for k in REQUIRED):
            return None
        if record["prediction_sha256"] != sha256_file(prediction_path):
            return None
        return record
    except (OSError, ValueError):
        return None
