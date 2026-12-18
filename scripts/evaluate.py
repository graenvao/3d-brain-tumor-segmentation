"""Reproducible region evaluation CLI.

Examples:
  python scripts/evaluate.py --pred output/patient369_prediction.npy \
      --ref data/BraTS20_Training_369/BraTS20_Training_369_seg.nii \
      --case BraTS20_Training_369 --out results/case369_metrics.json
Spacing is read from the reference NIfTI when available, else --spacing.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
try:
    from .metrics import region_metrics
    from .splits import load_splits
except ImportError:
    from metrics import region_metrics
    from splits import load_splits

def load_volume(path: Path):
    if path.suffix == ".npy":
        return np.load(path), None
    import nibabel as nib
    img = nib.load(path)
    return np.asarray(img.dataobj), tuple(float(z) for z in img.header.get_zooms()[:3])

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--case", default=None)
    ap.add_argument("--splits", default=str(Path(__file__).resolve().parents[1] / "splits.json"))
    ap.add_argument("--spacing", nargs=3, type=float, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    role = None
    if args.case:
        splits = load_splits(args.splits)
        role = next((r for r, cs in splits.items() if args.case in cs), None)
        if role is None:
            raise SystemExit(f"Case {args.case} not in split manifest; refusing unlabelled evaluation")
    pred, _ = load_volume(Path(args.pred))
    ref, ref_spacing = load_volume(Path(args.ref))
    spacing = tuple(args.spacing) if args.spacing else (ref_spacing or (1.0, 1.0, 1.0))
    result = {"case": args.case, "split_role": role, "spacing_mm": spacing,
              "regions": region_metrics(pred, ref, spacing),
              "note": "Checkpoint-selection cases are development results, not independent test estimates."}
    text = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n")
    print(text)

if __name__ == "__main__":
    main()
