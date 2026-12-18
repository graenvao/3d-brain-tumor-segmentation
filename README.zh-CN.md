**🌐 语言：** [English](./README.md) | **中文** | [Bahasa Indonesia](./README.id.md)

# 3D 脑肿瘤分割 (BraTS 2020) 🧠

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![MONAI](https://img.shields.io/badge/MONAI-0F6B72?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Live Demo planned](https://img.shields.io/badge/Live%20Demo-Planned-475569?style=flat-square)

3D U-Net 模型可从四个配准后的 MRI 图像中分割脑肿瘤亚区域：**FLAIR、T1、T1ce 和 T2**。Streamlit 查看器可以滚动浏览轴向切片，并将原始 FLAIR 图像与预测的肿瘤叠加图进行对比。

![病例 369 中间轴向切片上的原始 FLAIR 图像与预测的全肿瘤叠加图](output/3d_tumor_overlay.png)

## 🔬 主要功能

- **MONAI 3D U-Net** 结合四种 MRI 模态，为每个体素预测一个类别。
- **DiceFocalLoss** 将区域重叠损失与对难分类体素赋予更大权重的损失相结合，从而解决肿瘤与背景之间的类别不平衡问题。
- **全容积推理** 使用重叠的 3D 滑动窗口，并移除小于 100 个连通体素的预测区域。
- **交互式 Streamlit 仪表盘** 从磁盘读取选定的 FLAIR 切片和预测切片，并可在全肿瘤（Whole Tumor）、肿瘤核心（Tumor Core）与增强肿瘤（Enhancing Tumor）之间切换。

## 📊 结果

| 病例 369 的评估结果 | Dice |
| --- | ---: |
| **全肿瘤验证 · 完整 3D 容积** | **0.87** |
| 全肿瘤 · 中间轴向切片 | 0.85 |

模型在病例 **367** 和 **368** 上训练了 15 个 epoch。病例 **369** 被保留用于检查点选择和评估。该分数是单个病例（n=1）的开发结果，且该病例也用于检查点选择，并非独立测试估计。20-30 例独立评估等待正式 BraTS 数据授权。

## 🚀 本地运行

### 1. 克隆并安装

使用 Python 3.11 和 Git LFS 获取模型检查点。

```bash
git lfs install
git clone https://github.com/graenvao/3d-brain-tumor-segmentation.git
cd 3d-brain-tumor-segmentation
git lfs pull
python -m venv .venv
```

在 PowerShell 中使用 `.\.venv\Scripts\Activate.ps1` 激活环境，或在 macOS 或 Linux 上使用 `source .venv/bin/activate`。然后安装依赖：

```bash
python -m pip install -r requirements.txt
```

### 2. 添加 BraTS 数据

对于查看器，本仓库不重新分发 BraTS 数据；所有病例（367、368、369）请通过 [BraTS 2020 官方注册页面](https://www.med.upenn.edu/cbica/brats2020/registration.html)申请病例 367 和 368。将每个病例直接放在 `data/` 目录下，并保留其原始文件夹和文件名。

```text
data/
├── BraTS20_Training_367/
├── BraTS20_Training_368/
└── BraTS20_Training_369/
```

推理使用后缀为 `_flair`、`_t1`、`_t1ce` 和 `_t2` 的四个 MRI 图像。训练还需要每个病例的 `_seg` 参考掩膜。

### 3. 打开仪表盘

```bash
python -m streamlit run app.py
```

打开终端中打印的本地 URL。托管查看器每次交互读取一个 FLAIR 切片和一个已保存的预测切片。更新检查点或扫描数据后，请在本地运行 `python scripts/predict.py` 以重新生成 `output/patient369_prediction.npy`，并随更新后的输入一起发布。如需在 CUDA GPU 上重新训练，请运行 `python scripts/train.py`。

## 📚 数据集与引用

数据来源与使用条款：[MICCAI BraTS 2020 · 宾夕法尼亚大学 CBICA](https://www.med.upenn.edu/cbica/brats2020/data.html)。

- Menze 等（2015），[The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)](https://doi.org/10.1109/TMI.2014.2377694)。
- Bakas 等（2017），[Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features](https://doi.org/10.1038/sdata.2017.117)。
- Bakas 等（2018），[Identifying the Best Machine Learning Algorithms for Brain Tumor Segmentation, Progression Assessment, and Overall Survival Prediction in the BRATS Challenge](https://arxiv.org/abs/1811.02629)。
