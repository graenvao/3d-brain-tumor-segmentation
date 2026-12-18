**🌐 Language:** **English** | [中文](./README.zh-CN.md) | [Bahasa Indonesia](./README.id.md)

# 3D Brain Tumor Segmentation (BraTS 2020) 🧠

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![MONAI](https://img.shields.io/badge/MONAI-0F6B72?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Live Demo planned](https://img.shields.io/badge/Live%20Demo-Planned-475569?style=flat-square)

A 3D U-Net segments brain tumor subregions from four co-registered MRI volumes: **FLAIR, T1, T1ce, and T2**. The Streamlit viewer lets you scroll through axial slices and compare the original FLAIR with the predicted tumor overlay.

## 🔬 Key Features

- **MONAI 3D U-Net** combines four MRI modalities and predicts a class for each voxel.
- **DiceFocalLoss** combines region overlap with a loss that gives more weight to hard-to-classify voxels, addressing the imbalance between tumor and background.
- **Full-volume inference** uses overlapping 3D windows and removes predicted regions smaller than 100 connected voxels.
- **Interactive Streamlit dashboard** reads the selected FLAIR and prediction slices from disk and lets you switch among Whole Tumor, Tumor Core, and Enhancing Tumor.

## 📊 Results

| Evaluation on case 369 | Dice |
| --- | ---: |
| **Whole tumor · full 3D volume (development, n=1)** | **0.87** |
| Whole tumor · middle axial slice | 0.85 |

The model trained for 15 epochs on only two patients, cases **367** and **368** (see `splits.json`). Case **369** was used for checkpoint selection, so its score is a development result on a single patient (n=1), not an independent test estimate. Independent evaluation on 20-30 held-out patients is pending authorized BraTS data access. Region metrics (WT/TC/ET Dice, HD95, precision/recall, volumes) can be reproduced with `python scripts/evaluate.py --pred <prediction.npy> --ref <seg.nii> --case BraTS20_Training_369`.

## 🚀 Run Locally

### 1. Clone and Install

Use Python 3.11 and Git LFS to retrieve the model checkpoint.

```bash
git lfs install
git clone https://github.com/graenvao/3d-brain-tumor-segmentation.git
cd 3d-brain-tumor-segmentation
git lfs pull
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux. Then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

### 2. Add the BraTS Data

BraTS data is not redistributed by this repository: no patient MRI volumes, reference masks, or derived prediction files are included in this repo or its history (removed 2026-12-19). The viewer therefore shows a data-not-available message until you add your own authorized copy locally; obtain every case (367, 368, and 369) through the [official BraTS 2020 registration page](https://www.med.upenn.edu/cbica/brats2020/registration.html). Place each case directly under `data/`, keeping its original folder and file names.

```text
data/
├── BraTS20_Training_367/
├── BraTS20_Training_368/
└── BraTS20_Training_369/
```

Inference uses the four MRI volumes with suffixes `_flair`, `_t1`, `_t1ce`, and `_t2`. Training also needs the `_seg` reference mask for each case.

### 3. Open the Dashboard

```bash
python -m streamlit run app.py
```

Open the local URL printed in the terminal. The hosted viewer reads one FLAIR slice and one saved prediction slice per interaction. After updating the checkpoint or scans, run `python scripts/predict.py` locally to regenerate `output/patient369_prediction.npy` together with its provenance sidecar `output/prediction_provenance.json`; the viewer hides metrics whose sidecar hash does not match the prediction. To retrain on a CUDA GPU, run `python scripts/train.py`.

## 📚 Dataset and Citations

Data source and usage terms: [MICCAI BraTS 2020 · University of Pennsylvania CBICA](https://www.med.upenn.edu/cbica/brats2020/data.html).

- Menze et al. (2015), [The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)](https://doi.org/10.1109/TMI.2014.2377694).
- Bakas et al. (2017), [Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features](https://doi.org/10.1038/sdata.2017.117).
- Bakas et al. (2018), [Identifying the Best Machine Learning Algorithms for Brain Tumor Segmentation, Progression Assessment, and Overall Survival Prediction in the BRATS Challenge](https://arxiv.org/abs/1811.02629).
