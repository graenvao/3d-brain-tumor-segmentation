"""Interactive axial viewer for the BraTS 2020 segmentation demo."""

from pathlib import Path

import nibabel as nib
import numpy as np
import streamlit as st
ROOT = Path(__file__).resolve().parent
PATIENT = ROOT / "data" / "BraTS20_Training_369"
MASK = ROOT / "output" / "patient369_prediction.npy"
SIDECAR = ROOT / "output" / "prediction_provenance.json"
TITLE = "3D Brain Tumor Segmentation (BraTS 2020)"
STYLES = """
<style>
    .stApp {
        --ink: #edf8fc;
        --muted: #a6becb;
        --line: #263c4b;
        --cyan: #61e9f5;
        background: #090f16;
        color: var(--ink);
        color-scheme: dark;
    }
    .stApp [data-testid="stHeader"] { background: #090f16; }
    .stApp [data-testid="stHeader"] button,
    .stApp [data-testid="stSidebarCollapseButton"] button,
    .stApp [data-testid="stExpandSidebarButton"],
    .stApp [data-testid="stSidebarCollapseButton"] svg,
    .stApp [data-testid="stExpandSidebarButton"] svg { color: var(--ink); }
    .stMainBlockContainer { max-width: 1320px; padding-top: 3.6rem; }
    [data-testid="stSidebar"] {
        background: #101923;
        border-right: 1px solid var(--line);
    }
    .stApp h1, .stApp h2, .stApp h3, .stApp label p { color: var(--ink); }
    .stApp [data-testid="stCaptionContainer"] p { color: #a6becb !important; }
    .stApp [data-testid="stWidgetLabel"] svg,
    .stApp [data-baseweb="select"] svg { color: var(--muted); }
    .stApp [data-baseweb="select"] > div {
        background: #172431;
        border-color: #3a5667;
        color: var(--ink);
    }
    .stApp [data-baseweb="popover"] [role="listbox"] {
        background: #172431;
        color: var(--ink);
    }
    .stApp [role="option"]:hover { background: #223a49; }
    .stApp [role="option"][aria-selected="true"] { background: #254655; }
    .stApp :focus-visible { outline: 2px solid var(--cyan); outline-offset: 3px; }
    .stApp [data-baseweb="select"]:focus-within {
        outline: 2px solid var(--cyan);
        outline-offset: 3px;
        border-radius: 8px;
    }
    .stApp [data-baseweb="select"] input:focus-visible { outline: none; }
    .stApp ::selection { background: #246477; color: white; }
    /* Keep Streamlit's dynamic progress stops and shift its red fill to cyan. */
    [data-testid="stSlider"] [data-baseweb="slider"] > div > div > div:nth-child(2) {
        filter: hue-rotate(180deg);
    }
    [data-testid="stSlider"] [role="slider"] {
        background: var(--cyan);
        box-shadow: 0 0 0 4px #61e9f533;
    }
    [data-testid="stSliderThumbValue"] { color: var(--cyan); }
    [data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] {
        color: var(--muted);
    }
    .viewer-banner {
        padding: clamp(1rem, 3vw, 2.1rem);
        border: 1px solid #365764;
        border-radius: 14px;
        background: radial-gradient(ellipse at top right, #153a47, transparent 70%), #101b27;
    }
    .viewer-banner h1 {
        margin: 0;
        padding: 0;
        font-size: clamp(1.65rem, 3.1vw, 2.65rem);
        line-height: 1.16;
        letter-spacing: -.025em;
        text-wrap: balance;
    }
    .viewer-banner p {
        margin: .65rem 0 0;
        color: var(--cyan);
        font-size: .96rem;
    }
    .stApp [data-testid="stMetric"] {
        background: #101923;
        border: 1px solid var(--line);
        padding: .85rem 1rem;
        border-radius: 12px;
    }
    .stApp [data-testid="stMetricLabel"] p { color: var(--muted); }
    .stApp [data-testid="stMetricValue"] {
        color: var(--cyan);
        font-size: clamp(1.32rem, 2vw, 1.85rem);
        font-variant-numeric: tabular-nums;
    }
    .stApp [data-testid="stMetricValue"] > div { white-space: normal; }
    .st-key-original, .st-key-prediction {
        background: #101923;
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: .75rem;
    }
    :is(.st-key-original, .st-key-prediction) [data-testid="stImage"] {
        background: #000;
        border-radius: 8px;
        overflow: hidden;
        justify-content: center;
    }
    :is(.st-key-original, .st-key-prediction) img {
        display: block;
        width: 100%;
        max-height: min(49vh, 560px);
        object-fit: contain;
    }
    :is(.st-key-original, .st-key-prediction) [data-testid="stImageCaption"] {
        background: #101923;
        font-size: .96rem;
        padding: .7rem .4rem .3rem;
    }
    :is(.st-key-original, .st-key-prediction) [data-testid="stImageCaption"],
    :is(.st-key-original, .st-key-prediction) [data-testid="stImageCaption"] p {
        color: #edf8fc !important;
    }
    @media (max-width: 640px) {
        .stMainBlockContainer { padding-top: 3.2rem; }
        :is(.st-key-original, .st-key-prediction) img { max-height: none; }
    }
</style>
"""

# Dataset preprocessing remaps the original enhancing-tumor label 4 to 3.
REGIONS = {
    "Whole Tumor": (1, 2, 3),
    "Tumor Core": (1, 3),
    "Enhancing Tumor": (3,),
}


def main() -> None:
    st.set_page_config(layout="wide", page_title="Brain Tumor AI", page_icon="🧠")
    st.markdown(STYLES, unsafe_allow_html=True)
    st.markdown(
        f'<header class="viewer-banner"><h1>🧠 {TITLE}</h1>'
        '<p>Powered by PyTorch &amp; MONAI</p></header>',
        unsafe_allow_html=True,
    )
    st.caption("Patient 369 · Axial FLAIR · checkpoint-selection case (n=1 development result, not independent test)")

    try:
        flair_path = PATIENT / f"{PATIENT.name}_flair.nii"
        if not flair_path.is_file():
            flair_path = flair_path.with_suffix(".nii.gz")
        flair = nib.load(flair_path)
        labels = np.load(MASK, mmap_mode="r", allow_pickle=False)
        if flair.shape != labels.shape:
            raise ValueError("FLAIR and the saved prediction have different shapes.")
    except (OSError, ValueError, nib.filebasedimages.ImageFileError) as error:
        st.warning("BraTS patient data is not distributed with this repository, so the viewer has nothing to display yet. "
                   "Obtain case 369 through the official BraTS 2020 registration, place it under data/BraTS20_Training_369/, "
                   "then run python scripts/predict.py to generate the prediction locally.")
        st.caption(f"Details: {error}")
        st.stop()

    depth = flair.shape[-1]
    with st.sidebar:
        st.header("Viewer controls")
        z = st.slider("Axial slice (Z index)", 0, depth - 1, depth // 2)
        region = st.selectbox("Tumor region", list(REGIONS))
        st.caption("Red highlights the selected predicted tumor region.")

    dice_metric, slice_metric, region_metric = st.columns(3)
    # Only show a metric bound to this exact prediction file by provenance hash.
    import sys; sys.path.insert(0, str(ROOT / "scripts"))
    from provenance import load_verified_sidecar
    record = load_verified_sidecar(SIDECAR, MASK)
    region_key = {"Whole Tumor": "WT", "Tumor Core": "TC", "Enhancing Tumor": "ET"}[region]
    metrics = (record or {}).get("metrics") or {}
    if region_key in metrics:
        dice_metric.metric(f"{region} Dice (case 369, n=1 development)",
                           f"{metrics[region_key]['dice']:.3f}",
                           help="Checkpoint-selection case, not an independent test estimate.")
    else:
        dice_metric.metric(f"{region} Dice", "Not evaluated",
                           help="No verified provenance sidecar for this prediction; stale metrics are hidden.")
    slice_metric.metric("Slice Z", f"{z} / {depth - 1}")
    region_metric.metric("Tumor Region", region)

    # Both panels use the same display window and orientation.
    flair_slice = np.asarray(flair.dataobj[:, :, z], dtype=np.float32)
    del flair
    peak = float(flair_slice.max())
    gray = np.flipud((np.clip(flair_slice / (peak if peak > 0 else 1), 0, 1) * 255).astype(np.uint8).T)
    mask = np.isin(np.flipud(labels[:, :, z].T), REGIONS[region])
    del labels, flair_slice
    overlay = np.repeat(gray[:, :, None], 3, axis=2)
    overlay[mask] = (overlay[mask].astype(np.float32) + (255, 0, 0)) * 0.5

    left, right = st.columns(2)
    with left.container(key="original"):
        st.image(gray, caption="Original FLAIR MRI", width="stretch")
    with right.container(key="prediction"):
        st.image(overlay, caption="AI Prediction Overlay", width="stretch")
    st.caption(f"{region} · {mask.sum():,} highlighted pixels at Z = {z}")


if __name__ == "__main__":
    main()
