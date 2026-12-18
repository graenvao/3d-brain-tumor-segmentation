"""Load paired 3D MRI and segmentation patches from a BraTS patient."""

from pathlib import Path

import torch
from monai.data import DataLoader, Dataset
from monai.transforms import (
    CenterSpatialCropd,
    Compose,
    EnsureChannelFirstd,
    LoadImaged,
    MapLabelValued,
    NormalizeIntensityd,
    RandFlipd,
    RandRotate90d,
    RandSpatialCropd,
    RandZoomd,
    SpatialCropd,
)


MODALITIES = ("flair", "t1", "t1ce", "t2")
PATCH_SIZE = (128, 128, 128)


def find_volume(patient_dir: Path, suffix: str) -> Path:
    stem = f"{patient_dir.name}_{suffix}"
    for extension in (".nii.gz", ".nii"):
        path = patient_dir / f"{stem}{extension}"
        if path.is_file():
            return path
    raise FileNotFoundError(f"Expected {stem}.nii or {stem}.nii.gz in {patient_dir}")


def create_dataloader(patient_dir: str | Path, *, split: str | None = None) -> DataLoader:
    """Load cases named by splits.json. No implicit single-patient fallback:
    splitting one patient into train/val halves leaks anatomy across splits."""
    patient_dir = Path(patient_dir)
    root = Path(__file__).resolve().parents[1]
    if split is None:
        patients = [patient_dir]
    else:
        from splits import cases_for, load_splits
        role = {"train": "train", "val": "checkpoint_selection"}.get(split)
        if role is None:
            raise ValueError("split must be 'train', 'val', or None")
        data_root = patient_dir if patient_dir.name == "data" else root / "data"
        patients = [data_root / case for case in cases_for(load_splits(root / "splits.json"), role)]
        missing = [str(p) for p in patients if not p.is_dir()]
        if missing:
            raise FileNotFoundError(f"Split cases missing on disk (obtain via official BraTS access): {missing}")
    keys = ("image", "label")
    region = []
    crop = RandSpatialCropd(keys=keys, roi_size=PATCH_SIZE, random_size=False)
    if split == "val":
        crop = CenterSpatialCropd(keys, roi_size=PATCH_SIZE)
    augmentations = []
    if split == "train":
        augmentations = [
            RandFlipd(keys, prob=0.5, spatial_axis=0),
            RandRotate90d(keys, prob=0.5, spatial_axes=(0, 1)),
            RandZoomd(keys, prob=0.4, min_zoom=0.9, max_zoom=1.1,
                      mode=("trilinear", "nearest"), keep_size=True),
        ]
    transforms = Compose(
        [
            LoadImaged(keys=keys, reader="NibabelReader", image_only=True),
            EnsureChannelFirstd(keys=keys),
            *region,
            NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
            crop,
            *augmentations,
            MapLabelValued(
                keys="label", orig_labels=[4], target_labels=[3], dtype=torch.long
            ),
        ]
    )
    samples = [
        {"image": [find_volume(path, modality) for modality in MODALITIES],
         "label": find_volume(path, "seg")}
        for path in patients
    ]
    return DataLoader(Dataset(data=samples, transform=transforms), batch_size=1,
                      shuffle=split == "train")


def smoke_test() -> None:
    project_dir = Path(__file__).resolve().parents[1]
    loader = create_dataloader(project_dir / "data" / "BraTS20_Training_369")
    batch = next(iter(loader))
    image, label = batch["image"], batch["label"]

    assert image.shape == (1, len(MODALITIES), *PATCH_SIZE), image.shape
    assert label.shape == (1, 1, *PATCH_SIZE), label.shape
    assert label.dtype == torch.long, label.dtype
    labels = label.unique().tolist()
    assert set(labels) <= {0, 1, 2, 3}, labels
    print(f"Image batch shape: {tuple(image.shape)}")
    print(f"Label batch shape: {tuple(label.shape)}")
    print(f"Labels in patch: {labels}")


if __name__ == "__main__":
    smoke_test()
