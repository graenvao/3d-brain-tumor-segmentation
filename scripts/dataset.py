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
    """Accept a patient or a data root. Hold out the last sorted case for validation."""
    patient_dir = Path(patient_dir)
    patients = sorted(path for path in patient_dir.glob("BraTS20_Training_*") if path.is_dir())
    if not patients:
        patients = [patient_dir]
    keys = ("image", "label")
    region = []
    crop = RandSpatialCropd(keys=keys, roi_size=PATCH_SIZE, random_size=False)
    if split is not None:
        if split not in ("train", "val"):
            raise ValueError("split must be 'train', 'val', or None")
        if len(patients) > 1:
            patients = patients[:-1] if split == "train" else patients[-1:]
        else:
            x_slice = slice(0, 128) if split == "train" else slice(128, None)
            region.append(SpatialCropd(keys, roi_slices=(x_slice, slice(None), slice(None))))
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
