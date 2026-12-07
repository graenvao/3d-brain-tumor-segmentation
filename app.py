"""Interactive axial viewer for the BraTS 2020 segmentation demo."""

from pathlib import Path

import numpy as np
import streamlit as st

from scripts.dataset import MODALITIES, find_volume
from scripts.predict import infer_volume


ROOT = Path(__file__).resolve().parent
PATIENT = ROOT / "data" / "BraTS20_Training_369"
CHECKPOINT = ROOT / "output" / "unet3d_best.pth"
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


@st.cache_data(show_spinner="Running 3D segmentation for patient 369…", max_entries=1)
def load_prediction(file_versions: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Cache by modification times so replacing a scan or checkpoint refreshes it."""
    flair, labels, _ = infer_volume(PATIENT, CHECKPOINT)
    return flair, labels


def main() -> None:
    st.set_page_config(layout="wide", page_title="Brain Tumor AI", page_icon="🧠")
    st.markdown(STYLES, unsafe_allow_html=True)
    st.markdown(
        f'<header class="viewer-banner"><h1>🧠 {TITLE}</h1>'
        '<p>Powered by PyTorch &amp; MONAI</p></header>',
        unsafe_allow_html=True,
    )
    st.caption("Patient 369 · Axial FLAIR · BraTS 2020 validation case")

    try:
        files = [CHECKPOINT, *(find_volume(PATIENT, modality) for modality in MODALITIES)]
        flair, labels = load_prediction(tuple(path.stat().st_mtime_ns for path in files))
    except FileNotFoundError as error:
        st.error(f"Add the model checkpoint and all four patient MRI volumes. {error}")
        st.stop()

    depth = flair.shape[-1]
    with st.sidebar:
        st.header("Viewer controls")
        z = st.slider("Axial slice (Z index)", 0, depth - 1, depth // 2)
        region = st.selectbox("Tumor region", list(REGIONS))
        st.caption("Red highlights the selected predicted tumor region.")

    dice_metric, slice_metric, region_metric = st.columns(3)
    dice_metric.metric("Validation Dice", "0.87", help="Whole-volume Dice on patient 369 for the portfolio checkpoint.")
    slice_metric.metric("Slice Z", f"{z} / {depth - 1}")
    region_metric.metric("Tumor Region", region)

    # Both panels use the same display window and orientation.
    flair_slice = np.flipud(flair[:, :, z].T)
    peak = float(flair_slice.max())
    gray = (np.clip(flair_slice / (peak if peak > 0 else 1), 0, 1) * 255).astype(np.uint8)
    mask = np.isin(np.flipud(labels[:, :, z].T), REGIONS[region])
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
