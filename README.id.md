**🌐 Bahasa:** [English](./README.md) | [中文](./README.zh-CN.md) | **Bahasa Indonesia**

# Segmentasi Tumor Otak 3D (BraTS 2020) 🧠

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![MONAI](https://img.shields.io/badge/MONAI-0F6B72?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Live Demo planned](https://img.shields.io/badge/Live%20Demo-Planned-475569?style=flat-square)

Sebuah 3D U-Net mensegmentasi subwilayah tumor otak dari empat volume MRI yang sudah terdaftar bersama: **FLAIR, T1, T1ce, dan T2**. Penampil Streamlit memungkinkan Anda menelusuri irisan aksial dan membandingkan FLAIR asli dengan hamparan tumor hasil prediksi.

![FLAIR asli dan hamparan seluruh tumor hasil prediksi pada irisan aksial tengah kasus 369](output/3d_tumor_overlay.png)

## 🔬 Fitur Utama

- **MONAI 3D U-Net** menggabungkan empat modalitas MRI dan memprediksi satu kelas untuk setiap voksel.
- **DiceFocalLoss** menggabungkan kerugian tumpang tindih wilayah dengan kerugian yang memberi bobot lebih besar pada voksel yang sulit diklasifikasikan, sehingga mengatasi ketidakseimbangan antara tumor dan latar belakang.
- **Inferensi volume penuh** menggunakan jendela 3D yang saling tumpang tindih dan menghapus wilayah prediksi yang lebih kecil dari 100 voksel terhubung.
- **Dasbor Streamlit interaktif** membaca irisan FLAIR dan irisan prediksi yang dipilih dari disk, dan memungkinkan Anda beralih antara Whole Tumor, Tumor Core, dan Enhancing Tumor.

## 📊 Hasil

| Evaluasi pada kasus 369 | Dice |
| --- | ---: |
| **Validasi seluruh tumor · volume 3D penuh** | **0.87** |
| Seluruh tumor · irisan aksial tengah | 0.85 |

Model dilatih selama 15 epoch pada kasus **367** dan **368**. Kasus **369** disisihkan untuk pemilihan checkpoint dan evaluasi. Skor ini hasil development pada satu pasien (n=1) yang juga dipakai memilih checkpoint, bukan estimasi test independen. Evaluasi independen 20-30 pasien menunggu akses data BraTS resmi.

## 🚀 Menjalankan Secara Lokal

### 1. Clone dan Instal

Gunakan Python 3.11 dan Git LFS untuk mengambil checkpoint model.

```bash
git lfs install
git clone https://github.com/graenvao/3d-brain-tumor-segmentation.git
cd 3d-brain-tumor-segmentation
git lfs pull
python -m venv .venv
```

Aktifkan environment dengan `.\.venv\Scripts\Activate.ps1` di PowerShell atau `source .venv/bin/activate` di macOS atau Linux. Kemudian instal dependensinya:

```bash
python -m pip install -r requirements.txt
```

### 2. Tambahkan Data BraTS

Untuk penampil, Data BraTS tidak didistribusikan ulang oleh repo ini; minta semua kasus (367, 368, 369) melalui [halaman registrasi resmi BraTS 2020](https://www.med.upenn.edu/cbica/brats2020/registration.html). Letakkan setiap kasus langsung di bawah `data/`, dengan tetap mempertahankan nama folder dan file aslinya.

```text
data/
├── BraTS20_Training_367/
├── BraTS20_Training_368/
└── BraTS20_Training_369/
```

Inferensi menggunakan empat volume MRI dengan akhiran `_flair`, `_t1`, `_t1ce`, dan `_t2`. Pelatihan juga memerlukan masker referensi `_seg` untuk setiap kasus.

### 3. Buka Dasbor

```bash
python -m streamlit run app.py
```

Buka URL lokal yang tercetak di terminal. Penampil yang di-hosting membaca satu irisan FLAIR dan satu irisan prediksi yang tersimpan per interaksi. Setelah memperbarui checkpoint atau pemindaian, jalankan `python scripts/predict.py` secara lokal untuk membuat ulang `output/patient369_prediction.npy` dan publikasikan bersama input yang diperbarui. Untuk melatih ulang pada GPU CUDA, jalankan `python scripts/train.py`.

## 📚 Dataset dan Sitasi

Sumber data dan ketentuan penggunaan: [MICCAI BraTS 2020 · University of Pennsylvania CBICA](https://www.med.upenn.edu/cbica/brats2020/data.html).

- Menze dkk. (2015), [The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)](https://doi.org/10.1109/TMI.2014.2377694).
- Bakas dkk. (2017), [Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features](https://doi.org/10.1038/sdata.2017.117).
- Bakas dkk. (2018), [Identifying the Best Machine Learning Algorithms for Brain Tumor Segmentation, Progression Assessment, and Overall Survival Prediction in the BRATS Challenge](https://arxiv.org/abs/1811.02629).
