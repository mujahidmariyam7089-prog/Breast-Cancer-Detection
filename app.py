"""Interactive editorial web app for the CBIS-DDSM Breast Lesion Classifier.

Run from the project root:
    py -m streamlit run app.py

Research prototype ONLY — analyzes cropped mammogram X-ray images (CBIS-DDSM).
NOT for clinical diagnosis and NOT capable of detecting cancer from a webcam or phone camera.
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from html import escape
from pathlib import Path

import cv2
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data.dataset import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from evaluation.threshold_analysis import confusion_counts, rates  # noqa: E402
from models.baseline_cnn import get_model  # noqa: E402
from visualization.gradcam import edge_fraction, get_target_layer  # noqa: E402

DATA_ROOT = ROOT / "data" / "cbis-ddsm"
FULL_CSV = ROOT / "splits" / "full_annotated.csv"
ENSEMBLE_PROBS = ROOT / "outputs" / "ensemble" / "ensemble_probs.npz"
THRESHOLD_JSON = ROOT / "outputs" / "figures" / "threshold_ensemble" / "threshold_results_ensemble.json"

RELEASE_BASE = (
    "https://github.com/mujahidmariyam7089-prog/Breast-Cancer-Detection/"
    "releases/download/v1.0.0"
)

RELEASE_ASSETS = [
    (
        "exp_stretch_s1_best_model.pt",
        "outputs/kaggle_exp/exp_stretch_s1/transfer_efficientnet_b0_stretch_s1_20261228_082531/best_model.pt",
        "59da58684ac193f70536aa4f0ea93fddf3c9c655b7ce4f3d9912bb250e02dcb4",
    ),
    (
        "exp_stretch_s2_best_model.pt",
        "outputs/kaggle_exp/exp_stretch_s2/transfer_efficientnet_b0_stretch_s2_20261228_083235/best_model.pt",
        "a37a243fdadd928e28f892943488436295a4b0a99dbadb05a28211fb52be2f50",
    ),
    (
        "exp_stretch_s3_best_model.pt",
        "outputs/kaggle_exp/exp_stretch_s3/transfer_efficientnet_b0_stretch_s3_20261228_083545/best_model.pt",
        "65bd0d1cb6e0b26096eaf0deab905937e78a9a9329631cb2aa326dd5f4398ce3",
    ),
    (
        "ensemble_probs.npz",
        "outputs/ensemble/ensemble_probs.npz",
        "a04c43db7b59ad15da863226ec1b081cca432d34c767a53763afc45b9f8547d2",
    ),
    (
        "threshold_results_ensemble.json",
        "outputs/figures/threshold_ensemble/threshold_results_ensemble.json",
        "6862759396d4a80c81746462a807490b9de90d89c5804b55c355e4ec29bfcba2",
    ),
]

DEFAULT_PRESETS = {
    "Sensitivity >= 85% (val)": 0.269,
    "Youden optimal (val)": 0.375,
    "Sensitivity >= 90% (val)": 0.189,
    "Default (0.50)": 0.500,
    "Custom": None,
}

# Restrained clinical-editorial pastel palette
PALETTE = {
    "bg": "#F8F5F0",
    "surface": "#FFFFFF",
    "linen": "#F1EDE5",
    "border": "#E4DDD2",
    "border_strong": "#D3CABA",
    "ink": "#24282C",
    "muted": "#666A70",
    "sage": "#5B7A6E",
    "sage_soft": "#EBF2EE",
    "sage_ink": "#365147",
    "slate": "#5C7388",
    "slate_soft": "#EDF2F6",
    "rose": "#A85C54",
    "rose_soft": "#F8EDEB",
    "rose_ink": "#7A3E38",
    "sand": "#9A7440",
    "sand_soft": "#F6F0E4",
    "sand_ink": "#6B4F28",
}

# Muted sage -> warm sand -> dusty terracotta heatmap (replaces harsh rainbow JET)
CLINICAL_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "clinical_pastel",
    ["#7F9C93", "#D8C6A3", "#C88E73", "#A44E49"],
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=JetBrains+Mono:wght@400;500&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
  --bg: #F8F5F0;
  --surface: #FFFFFF;
  --linen: #F1EDE5;
  --border: #E4DDD2;
  --border-strong: #D3CABA;
  --ink: #24282C;
  --muted: #666A70;
  --sage: #5B7A6E;
  --sage-soft: #EBF2EE;
  --sage-ink: #365147;
  --rose: #A85C54;
  --rose-soft: #F8EDEB;
  --rose-ink: #7A3E38;
  --sand: #9A7440;
  --sand-soft: #F6F0E4;
  --sand-ink: #6B4F28;
  --slate: #5C7388;
}

html, body, [class*="css"], .stApp {
  font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
  background-color: var(--bg);
  color: var(--ink);
}

/* Remove harsh default top chrome while keeping sidebar toggle accessible */
header[data-testid="stHeader"] {
  background: rgba(248, 245, 240, 0.85);
  backdrop-filter: blur(6px);
  border-bottom: 1px solid transparent;
}
#MainMenu, footer {
  visibility: hidden;
}

.block-container {
  max-width: 1120px;
  padding-top: 3.6rem;
  padding-bottom: 4rem;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
  background-color: var(--linen);
  border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] .block-container {
  padding-top: 2rem;
}
.sidebar-eyebrow {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.68rem;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--sage);
  margin-bottom: 0.25rem;
}
.sidebar-title {
  font-family: 'Newsreader', Georgia, serif;
  font-size: 1.45rem;
  font-weight: 500;
  color: var(--ink);
  margin: 0 0 1.25rem 0;
  line-height: 1.15;
}
.model-chip {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 0.55rem 0.7rem;
  margin-bottom: 0.45rem;
  font-size: 0.78rem;
  line-height: 1.4;
}
.model-chip-name {
  font-family: 'JetBrains Mono', monospace;
  font-weight: 500;
  color: var(--ink);
  font-size: 0.74rem;
}
.model-chip-meta {
  color: var(--muted);
  font-size: 0.72rem;
}

/* Masthead */
.masthead {
  padding-bottom: 1.25rem;
  border-bottom: 1px solid var(--border);
  margin-bottom: 1.25rem;
}
.eyebrow {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.7rem;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--sage);
  margin-bottom: 0.5rem;
}
.masthead h1 {
  font-family: 'Newsreader', Georgia, serif;
  font-size: 2.55rem;
  font-weight: 500;
  letter-spacing: -0.02em;
  color: var(--ink);
  margin: 0 0 0.45rem 0;
  line-height: 1.08;
}
.masthead-sub {
  font-size: 0.98rem;
  color: var(--muted);
  max-width: 70ch;
  line-height: 1.55;
  margin: 0;
}

/* Quiet editorial callouts */
.callout {
  border-radius: 6px;
  padding: 0.85rem 1.05rem;
  margin: 0.9rem 0 1.35rem 0;
  font-size: 0.86rem;
  line-height: 1.55;
  border: 1px solid var(--border);
}
.callout strong {
  font-weight: 600;
}
.callout-sand {
  background: var(--sand-soft);
  border-left: 3px solid var(--sand);
  color: var(--sand-ink);
}
.callout-sage {
  background: var(--sage-soft);
  border-left: 3px solid var(--sage);
  color: var(--sage-ink);
}
.callout-rose {
  background: var(--rose-soft);
  border-left: 3px solid var(--rose);
  color: var(--rose-ink);
}
.callout-slate {
  background: #EDF2F6;
  border-left: 3px solid var(--slate);
  color: #364959;
}

/* Editorial specimen KPI cards */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 0.85rem;
  margin: 0.6rem 0 1rem 0;
}
.kpi-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.95rem 1.1rem;
}
.kpi-label {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.66rem;
  letter-spacing: 0.11em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 0.35rem;
}
.kpi-value {
  font-family: 'Newsreader', Georgia, serif;
  font-size: 1.85rem;
  font-weight: 500;
  color: var(--ink);
  line-height: 1.1;
  font-variant-numeric: tabular-nums;
}
.kpi-value.accent-rose { color: var(--rose-ink); }
.kpi-value.accent-sage { color: var(--sage-ink); }
.kpi-note {
  font-size: 0.74rem;
  color: var(--muted);
  margin-top: 0.25rem;
}

/* Image specimen frame */
.frame-label {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.68rem;
  letter-spacing: 0.11em;
  text-transform: uppercase;
  color: var(--muted);
  padding-bottom: 0.4rem;
  margin-bottom: 0.45rem;
  border-bottom: 1px solid var(--border);
}
.meta-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem 1.2rem;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 0.65rem 0.95rem;
  margin: 0.6rem 0 1rem 0;
  font-size: 0.8rem;
  color: var(--ink);
}
.meta-strip span.k {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.67rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--muted);
  margin-right: 0.35rem;
}
.section-heading {
  font-family: 'Newsreader', Georgia, serif;
  font-size: 1.38rem;
  font-weight: 500;
  color: var(--ink);
  margin: 1.4rem 0 0.5rem 0;
}
.subtle-note {
  font-size: 0.8rem;
  color: var(--muted);
  line-height: 1.5;
  margin-top: 0.45rem;
}
.colorbar-wrap {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  margin-top: 0.4rem;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.65rem;
  color: var(--muted);
}
.colorbar-grad {
  flex: 1;
  height: 6px;
  border-radius: 999px;
  background: linear-gradient(90deg, rgba(127,156,147,0.18), #7F9C93, #D8C6A3, #C88E73, #A44E49);
  border: 1px solid var(--border);
}

/* Tabs: refined underline bar */
div[data-baseweb="tab-list"] {
  gap: 1.8rem;
  border-bottom: 1px solid var(--border);
  background: transparent;
  margin-bottom: 1.4rem;
}
button[data-baseweb="tab"] {
  font-family: 'Plus Jakarta Sans', sans-serif !important;
  font-size: 0.9rem !important;
  font-weight: 500 !important;
  color: var(--muted) !important;
  padding: 0.65rem 0.1rem 0.75rem 0.1rem !important;
  background: transparent !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
  color: var(--ink) !important;
  font-weight: 600 !important;
}
div[data-baseweb="tab-highlight"] {
  background-color: var(--sage) !important;
  height: 2px !important;
}

/* File uploader */
section[data-testid="stFileUploaderDropzone"] {
  background-color: var(--surface);
  border: 1px dashed var(--border-strong);
  border-radius: 8px;
  padding: 1.5rem 1.25rem;
}
section[data-testid="stFileUploaderDropzone"]:hover {
  border-color: var(--sage);
  background-color: #FCFAF7;
}

/* Buttons */
.stButton > button {
  background-color: var(--surface);
  color: var(--ink);
  border: 1px solid var(--border-strong);
  border-radius: 6px;
  font-family: 'Plus Jakarta Sans', sans-serif;
  font-weight: 500;
  font-size: 0.85rem;
  padding: 0.45rem 0.95rem;
  transition: all 0.15s ease;
}
.stButton > button:hover {
  border-color: var(--sage);
  color: var(--sage-ink);
  background-color: var(--sage-soft);
}

/* Images crisp hairline border */
div[data-testid="stImage"] img {
  border-radius: 6px;
  border: 1px solid var(--border);
  background: #1C1F22;
}

/* Expander */
div[data-testid="stExpander"] {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  margin-top: 1.1rem;
}
div[data-testid="stExpander"] details summary {
  font-size: 0.86rem;
  font-weight: 500;
  color: var(--ink);
}

/* Dataframe */
div[data-testid="stDataFrame"] {
  border: 1px solid var(--border);
  border-radius: 6px;
  overflow: hidden;
}

/* Quiet footer */
.editorial-footer {
  margin-top: 2.8rem;
  padding-top: 1rem;
  border-top: 1px solid var(--border);
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 0.5rem;
  font-size: 0.76rem;
  color: var(--muted);
}
</style>
"""


st.set_page_config(
    page_title="Mammogram Lesion Review — CBIS-DDSM",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_release_assets() -> bool:
    """Download missing v1.0.0 weights/results from GitHub Releases and verify SHA-256."""
    missing = [(name, rel, sha) for name, rel, sha in RELEASE_ASSETS if not (ROOT / rel).exists()]
    if not missing:
        return True
    try:
        with st.spinner(f"Fetching {len(missing)} model asset(s) from GitHub Releases (v1.0.0)..."):
            for name, rel, expected_sha in missing:
                dest = ROOT / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(dest.suffix + ".part")
                urllib.request.urlretrieve(f"{RELEASE_BASE}/{name}", tmp)
                if _sha256(tmp) != expected_sha:
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError(f"SHA-256 checksum mismatch for {name}")
                tmp.replace(dest)
    except Exception as exc:
        callout(
            f"<strong>Could not download release assets (<code>v1.0.0</code>):</strong> {escape(str(exc))}",
            tone="rose",
        )
        return False
    return True


def callout(html_body: str, tone: str = "sand") -> None:
    st.markdown(f'<div class="callout callout-{tone}">{html_body}</div>', unsafe_allow_html=True)


def render_kpi_grid(items: list[tuple[str, str, str, str]]) -> None:
    """Render clean editorial KPI cards: (label, value, note, accent_class)."""
    cards = []
    for label, value, note, accent in items:
        cls = f"kpi-value {accent}".strip()
        note_html = f'<div class="kpi-note">{escape(note)}</div>' if note else ""
        cards.append(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">{escape(label)}</div>'
            f'<div class="{cls}">{escape(value)}</div>'
            f"{note_html}</div>"
        )
    st.markdown(f'<div class="kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def style_axes(ax, grid_axis: str = "both") -> None:
    ax.set_facecolor(PALETTE["surface"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PALETTE["border_strong"])
    ax.spines["bottom"].set_color(PALETTE["border_strong"])
    ax.tick_params(colors=PALETTE["muted"], labelsize=8.5)
    ax.xaxis.label.set_color(PALETTE["ink"])
    ax.yaxis.label.set_color(PALETTE["ink"])
    ax.title.set_color(PALETTE["ink"])
    ax.grid(axis=grid_axis, color="#EAE4DA", linestyle="--", linewidth=0.75, alpha=0.9)
    ax.set_axisbelow(True)


def blend_clinical_heatmap(rgb_float: np.ndarray, cam_map: np.ndarray, weight: float) -> np.ndarray:
    """Alpha-blend a calm pastel terracotta heatmap over grayscale anatomy."""
    cam_norm = np.clip(cam_map.astype(np.float32), 0.0, 1.0)
    colored = CLINICAL_CMAP(cam_norm)[..., :3].astype(np.float32)
    alpha = np.power(cam_norm, 1.15)[..., None] * float(weight)
    blended = rgb_float * (1.0 - alpha) + colored * alpha
    return np.clip(blended, 0.0, 1.0)


@st.cache_resource
def load_ensemble():
    """Load the 3-seed EfficientNet-B0 ensemble checkpoints (or fallback single run)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpts = sorted(ROOT.glob("outputs/kaggle_exp/exp_stretch_s*/*/best_model.pt"))
    if not ckpts:
        ckpts = sorted(ROOT.glob("outputs/models/transfer_efficientnet_b0_*/best_model.pt"))[:1]
    if not ckpts:
        return [], device

    loaded = []
    for ckpt_path in ckpts:
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ck.get("config", {})
        model = get_model(
            model_type=cfg.get("model_type", "transfer"),
            backbone=cfg.get("backbone", "efficientnet_b0"),
            num_classes=cfg.get("num_classes", 2),
            pretrained=False,
            freeze_backbone=False,
            dropout=cfg.get("dropout", 0.3),
        ).to(device)
        model.load_state_dict(ck["model_state_dict"])
        model.eval()
        label = (
            ckpt_path.parent.parent.name
            if "exp_" in ckpt_path.parent.parent.name
            else ckpt_path.parent.name
        )
        loaded.append(
            {
                "name": label,
                "path": str(ckpt_path.relative_to(ROOT)),
                "model": model,
                "img_size": int(cfg.get("img_size", 224)),
                "resize_mode": cfg.get("resize_mode", "stretch"),
                "val_auc": ck.get("val_auc"),
                "backbone": cfg.get("backbone", "efficientnet_b0"),
            }
        )
    return loaded, device


@st.cache_data
def load_test_metadata():
    if not FULL_CSV.exists():
        return pd.DataFrame()
    df = pd.read_csv(FULL_CSV)
    return df[df["split"] == "test"].reset_index(drop=True)


@st.cache_data
def load_saved_ensemble_results():
    probs = None
    table = None
    if ENSEMBLE_PROBS.exists():
        d = np.load(ENSEMBLE_PROBS, allow_pickle=True)
        probs = {
            "val": d["val"],
            "test": d["test"],
            "yv": d["yv"],
            "yt": d["yt"],
        }
    if THRESHOLD_JSON.exists():
        table = json.loads(THRESHOLD_JSON.read_text())
    return probs, table


def check_is_color_like(rgb: np.ndarray) -> float:
    """Return mean channel spread; mammograms are grayscale (~0)."""
    arr = rgb.astype(np.float32)
    return float(np.mean(np.max(arr, axis=2) - np.min(arr, axis=2)))


def preprocess_gray_image(gray: np.ndarray, img_size: int = 224, resize_mode: str = "stretch"):
    """Match dataset.py preprocessing: resize (stretch or pad), replicate 3ch, ImageNet norm."""
    if resize_mode == "pad":
        h, w = gray.shape[:2]
        scale = img_size / max(h, w)
        nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
        resized = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((img_size, img_size), dtype=np.uint8)
        y0 = (img_size - nh) // 2
        x0 = (img_size - nw) // 2
        canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
        sq = canvas
    else:
        sq = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_LINEAR)

    rgb_float = np.stack([sq] * 3, axis=-1).astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    norm = (rgb_float - mean) / std
    tensor = torch.from_numpy(norm).permute(2, 0, 1).unsqueeze(0).float()
    return tensor, rgb_float


def run_ensemble_inference(models, device, gray: np.ndarray, use_flip: bool, compute_cam: bool):
    """Run all loaded checkpoints and optionally average their Grad-CAM heatmaps."""
    per_model = []
    cams = []
    rgb_vis = None

    for item in models:
        x, rgb_float = preprocess_gray_image(
            gray, img_size=item["img_size"], resize_mode=item["resize_mode"]
        )
        rgb_vis = rgb_float
        x = x.to(device)
        model = item["model"]

        with torch.no_grad():
            p = float(F.softmax(model(x), dim=1)[0, 1].item())
            if use_flip:
                p_flip = float(F.softmax(model(torch.flip(x, dims=[3])), dim=1)[0, 1].item())
                p = 0.5 * (p + p_flip)

        per_model.append({"Model": item["name"], "P(malignant)": p})

        if compute_cam:
            layer = get_target_layer(model)
            with GradCAM(model=model, target_layers=[layer]) as cam:
                cam_map = cam(input_tensor=x, targets=[ClassifierOutputTarget(1)])[0]
            cams.append(cam_map)

    mean_prob = float(np.mean([r["P(malignant)"] for r in per_model]))
    mean_cam = np.mean(cams, axis=0) if cams else None
    if mean_cam is not None and mean_cam.max() > 0:
        mean_cam = np.clip(mean_cam / mean_cam.max(), 0.0, 1.0)
    return mean_prob, per_model, rgb_vis, mean_cam


def render_prediction_panel(
    gray: np.ndarray,
    models,
    device,
    threshold: float,
    use_flip: bool,
    compute_cam: bool,
    cam_weight: float,
    true_label: str | None = None,
):
    with st.spinner("Evaluating with ensemble..."):
        prob, per_model, rgb_vis, mean_cam = run_ensemble_inference(
            models, device, gray, use_flip=use_flip, compute_cam=compute_cam
        )

    flagged = prob >= threshold
    accent = "accent-rose" if flagged else "accent-sage"
    third_label = "Dataset Pathology" if true_label is not None else "Threshold Status"
    third_val = true_label.replace("_", " ").title() if true_label is not None else ("Above" if flagged else "Below")
    third_note = "Pathology label from CBIS-DDSM" if true_label is not None else f"Cut-off set at {threshold:.3f}"

    render_kpi_grid(
        [
            ("Ensemble Score", f"{prob:.1%}", "Mean P(malignant) across seeds", accent),
            ("Decision Threshold", f"{threshold:.3f}", "Validation-derived cut-off", ""),
            (third_label, third_val, third_note, ""),
        ]
    )

    if flagged:
        callout(
            "<strong>Above active threshold.</strong> The ensemble assigns a malignant probability at or above "
            f"<code>{threshold:.3f}</code>. This is a research output only and not a clinical diagnosis.",
            tone="rose",
        )
    else:
        callout(
            "<strong>Below active threshold.</strong> The ensemble assigns a malignant probability below "
            f"<code>{threshold:.3f}</code>. This is a research output only and not a clinical diagnosis.",
            tone="sage",
        )

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown('<div class="frame-label">01 &nbsp;Original crop</div>', unsafe_allow_html=True)
        st.image(gray, clamp=True, width="stretch")
        st.markdown(
            f'<div class="subtle-note">Native size: {gray.shape[1]} &times; {gray.shape[0]} px</div>',
            unsafe_allow_html=True,
        )
    with c2:
        img_sz = models[0]["img_size"]
        mode = models[0]["resize_mode"]
        st.markdown(
            f'<div class="frame-label">02 &nbsp;Model input ({img_sz}&times;{img_sz})</div>',
            unsafe_allow_html=True,
        )
        st.image(rgb_vis, clamp=True, width="stretch")
        st.markdown(
            f'<div class="subtle-note">Resize mode: <code>{escape(mode)}</code> &middot; 3-ch grayscale</div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown('<div class="frame-label">03 &nbsp;Grad-CAM focus</div>', unsafe_allow_html=True)
        if mean_cam is not None:
            overlay = blend_clinical_heatmap(rgb_vis.astype(np.float32), mean_cam, cam_weight)
            st.image(overlay, width="stretch")
            ef = edge_fraction(mean_cam)
            st.markdown(
                '<div class="colorbar-wrap"><span>Low</span><div class="colorbar-grad"></div><span>High</span></div>'
                f'<div class="subtle-note">Outer-20% border attention: <strong>{ef:.0%}</strong> '
                '(uniform flat map &approx; 63%). Shows relative activation, not clinical validity.</div>',
                unsafe_allow_html=True,
            )
        else:
            callout("Enable <strong>Grad-CAM overlay</strong> in the sidebar to inspect spatial focus.", tone="slate")

    with st.expander("Individual model breakdown"):
        df_pm = pd.DataFrame(per_model)
        df_pm["P(malignant)"] = df_pm["P(malignant)"].map(lambda v: round(v, 4))
        st.dataframe(df_pm, hide_index=True, width="stretch")

        fig, ax = plt.subplots(figsize=(6.4, 2.3), facecolor=PALETTE["surface"])
        style_axes(ax, grid_axis="x")
        ax.barh(df_pm["Model"], df_pm["P(malignant)"], color=PALETTE["slate"], height=0.52, alpha=0.88)
        ax.axvline(threshold, color=PALETTE["rose"], ls="--", lw=1.4, label=f"Threshold ({threshold:.3f})")
        ax.axvline(prob, color=PALETTE["sage"], ls="-", lw=1.8, label=f"Ensemble ({prob:.3f})")
        ax.set_xlim(0, 1)
        ax.set_xlabel("Predicted P(malignant)", fontsize=8.5)
        ax.legend(loc="lower right", frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], fontsize=8)
        plt.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)


def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="masthead">
          <div class="eyebrow">CBIS-DDSM &middot; Research Prototype</div>
          <h1>Mammogram Lesion Review</h1>
          <p class="masthead-sub">
            Interactive inspection tool for an EfficientNet-B0 ensemble trained on cropped breast lesion X-rays.
            Adjust validation-chosen operating thresholds and examine averaged Grad-CAM activation maps.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    callout(
        "<strong>For research review only — not for clinical or diagnostic use.</strong> "
        "This model operates strictly on grayscale cropped mammogram X-ray lesions from CBIS-DDSM. "
        "Consumer webcams or phone cameras cannot detect breast cancer and are intentionally unsupported.",
        tone="sand",
    )

    if not ensure_release_assets():
        return

    models, device = load_ensemble()
    if not models:
        callout(
            "No trained EfficientNet-B0 checkpoints were found under "
            "<code>outputs/kaggle_exp/exp_stretch_s*/*/best_model.pt</code>.",
            tone="rose",
        )
        return

    with st.sidebar:
        st.markdown('<div class="sidebar-eyebrow">Configuration</div>', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-title">Inference Settings</div>', unsafe_allow_html=True)

        preset_name = st.selectbox(
            "Operating threshold",
            options=list(DEFAULT_PRESETS.keys()),
            index=0,
            help="Presets were chosen on the validation set only (see Operating Thresholds tab).",
        )
        if DEFAULT_PRESETS[preset_name] is not None:
            threshold = float(DEFAULT_PRESETS[preset_name])
            st.markdown(
                f'<div class="subtle-note">Validation-derived cut-off: <code>{threshold:.3f}</code></div>',
                unsafe_allow_html=True,
            )
        else:
            threshold = st.slider("Custom threshold", 0.01, 0.99, 0.269, 0.005)

        st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
        use_flip = st.checkbox("Horizontal-flip averaging (TTA)", value=True)
        compute_cam = st.checkbox("Grad-CAM overlay", value=True)
        cam_weight = st.slider("Overlay opacity", 0.15, 0.90, 0.60, 0.05, disabled=not compute_cam)

        st.divider()
        st.markdown(
            f'<div class="sidebar-eyebrow">Ensemble &middot; {escape(str(device).upper())}</div>',
            unsafe_allow_html=True,
        )
        for m in models:
            auc_str = f"val AUC {m['val_auc']:.3f}" if isinstance(m["val_auc"], (int, float)) else ""
            st.markdown(
                f'<div class="model-chip">'
                f'<div class="model-chip-name">{escape(m["name"])}</div>'
                f'<div class="model-chip-meta">{escape(m["backbone"])} &middot; {escape(m["resize_mode"])} '
                f'&middot; {m["img_size"]}px {escape(auc_str)}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    tab_upload, tab_test, tab_roc = st.tabs(
        ["Upload Crop", "Test Set Archive", "Operating Thresholds"]
    )

    with tab_upload:
        st.markdown(
            '<div class="subtle-note" style="margin-bottom:0.8rem">'
            "Provide a grayscale cropped mammogram lesion image (<code>.jpg</code>, <code>.jpeg</code>, or <code>.png</code>). "
            "Full-field mammograms and natural photographs are outside the training distribution."
            "</div>",
            unsafe_allow_html=True,
        )
        uploaded = st.file_uploader("Upload cropped mammogram image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        if uploaded is not None:
            pil_img = Image.open(uploaded).convert("RGB")
            rgb = np.array(pil_img)
            spread = check_is_color_like(rgb)
            if spread > 12.0:
                callout(
                    "<strong>Color variation detected.</strong> This file does not appear to be a grayscale mammogram X-ray. "
                    "Predictions on non-mammogram images are not meaningful.",
                    tone="sand",
                )
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            render_prediction_panel(
                gray=gray,
                models=models,
                device=device,
                threshold=threshold,
                use_flip=use_flip,
                compute_cam=compute_cam,
                cam_weight=cam_weight,
            )

    with tab_test:
        test_df = load_test_metadata()
        if test_df.empty:
            callout(f"Test metadata file not found at <code>{escape(str(FULL_CSV))}</code>.", tone="slate")
        else:
            f1, f2, f3 = st.columns([1.2, 1.3, 0.9], gap="medium")
            abn_filter = f1.selectbox("Abnormality type", ["All", "mass", "calcification"])
            path_filter = f2.selectbox(
                "Pathology", ["All", "MALIGNANT", "BENIGN", "BENIGN_WITHOUT_CALLBACK"]
            )
            filtered = test_df.copy()
            if abn_filter != "All":
                filtered = filtered[filtered["abnormality_type"] == abn_filter]
            if path_filter != "All":
                filtered = filtered[filtered["pathology"] == path_filter]
            filtered = filtered.reset_index(drop=True)

            if filtered.empty:
                callout("No held-out test records match the selected filters.", tone="slate")
            else:
                if "test_pick_idx" not in st.session_state:
                    st.session_state.test_pick_idx = 0
                with f3:
                    st.markdown("<div style='height:1.65rem'></div>", unsafe_allow_html=True)
                    if st.button("Random case", width="stretch"):
                        rng = np.random.default_rng()
                        st.session_state.test_pick_idx = int(rng.integers(0, len(filtered)))

                max_idx = len(filtered) - 1
                default_idx = min(st.session_state.test_pick_idx, max_idx)
                idx = st.slider(
                    f"Record index ({len(filtered)} matching cases)",
                    0,
                    max_idx,
                    default_idx,
                )
                st.session_state.test_pick_idx = idx
                row = filtered.iloc[idx]

                img_path = DATA_ROOT / str(row["image_path"])
                meta_cols = [
                    ("patient_id", "Patient"),
                    ("abnormality_type", "Type"),
                    ("left_or_right_breast", "Side"),
                    ("image_view", "View"),
                    ("breast_density", "Density"),
                ]
                parts = [
                    f'<div><span class="k">{label}</span>{escape(str(row[col]))}</div>'
                    for col, label in meta_cols
                    if col in row.index and pd.notna(row[col])
                ]
                if pd.notna(row.get("crop_h")) and pd.notna(row.get("crop_w")):
                    parts.append(
                        f'<div><span class="k">Crop</span>{int(row["crop_w"])} &times; {int(row["crop_h"])} px</div>'
                    )
                st.markdown(f'<div class="meta-strip">{"".join(parts)}</div>', unsafe_allow_html=True)

                if not img_path.exists():
                    callout(
                        "Image file is not present locally under <code>data/cbis-ddsm/</code>. "
                        "Use the <strong>Upload Crop</strong> or <strong>Operating Thresholds</strong> tabs, "
                        "or download CBIS-DDSM locally to browse archive images.",
                        tone="slate",
                    )
                else:
                    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                    render_prediction_panel(
                        gray=gray,
                        models=models,
                        device=device,
                        threshold=threshold,
                        use_flip=use_flip,
                        compute_cam=compute_cam,
                        cam_weight=cam_weight,
                        true_label=str(row["pathology"]),
                    )

    with tab_roc:
        probs, table = load_saved_ensemble_results()
        if probs is None:
            callout(
                "Saved ensemble predictions were not found at <code>outputs/ensemble/ensemble_probs.npz</code>.",
                tone="slate",
            )
        else:
            pv, pt, yv, yt = probs["val"], probs["test"], probs["yv"], probs["yt"]
            val_auc = roc_auc_score(yv, pv)
            test_auc = roc_auc_score(yt, pt)

            tp, fp, fn, tn = confusion_counts(yt, pt, threshold)
            r = rates(tp, fp, fn, tn)
            vs = rates(*confusion_counts(yv, pv, threshold))["sensitivity"]

            render_kpi_grid(
                [
                    ("Test ROC-AUC", f"{test_auc:.3f}", "236 held-out patients", "accent-sage"),
                    ("Val ROC-AUC", f"{val_auc:.3f}", "234 validation patients", ""),
                    ("Test Sensitivity", f"{r['sensitivity']:.3f}", f"TP {tp} / FN {fn}", ""),
                    ("Test Specificity", f"{r['specificity']:.3f}", f"TN {tn} / FP {fp}", ""),
                    ("Val Sensitivity", f"{vs:.3f}", f"At cut-off {threshold:.3f}", ""),
                ]
            )

            st.markdown(
                f'<div class="subtle-note" style="margin-bottom:1.1rem">'
                f"At threshold <code>{threshold:.3f}</code> (test n={len(yt)}): "
                f"PPV <strong>{r['ppv']:.3f}</strong> &middot; NPV <strong>{r['npv']:.3f}</strong>. "
                "PPV and NPV reflect this dataset's ~44% test malignancy prevalence and would be far lower in general screening."
                "</div>",
                unsafe_allow_html=True,
            )

            grid = np.linspace(0, 1, 201)
            sens_v = [rates(*confusion_counts(yv, pv, t))["sensitivity"] for t in grid]
            spec_v = [rates(*confusion_counts(yv, pv, t))["specificity"] for t in grid]
            fpr, tpr, _ = roc_curve(yt, pt)

            fig, ax = plt.subplots(1, 2, figsize=(11.2, 4.3), facecolor=PALETTE["surface"])
            style_axes(ax[0])
            ax[0].plot(grid, sens_v, color=PALETTE["sage"], lw=2.0, label="Sensitivity (val)")
            ax[0].plot(grid, spec_v, color=PALETTE["slate"], lw=2.0, label="Specificity (val)")
            ax[0].axvline(threshold, color=PALETTE["rose"], ls="--", lw=1.4, label=f"Active ({threshold:.3f})")
            ax[0].set_xlabel("Threshold", fontsize=9)
            ax[0].set_ylabel("Rate", fontsize=9)
            ax[0].set_title("Validation threshold trade-off", fontsize=10.5, pad=10, loc="left")
            ax[0].legend(frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], fontsize=8)

            style_axes(ax[1])
            ax[1].plot(fpr, tpr, color=PALETTE["sage"], lw=2.0, label=f"Ensemble ROC (AUC {test_auc:.3f})")
            ax[1].plot([0, 1], [0, 1], color="#C8C0B4", ls="--", lw=1.1, label="Random chance")
            ax[1].scatter(
                [1 - r["specificity"]],
                [r["sensitivity"]],
                color=PALETTE["rose"],
                edgecolor=PALETTE["surface"],
                linewidth=1.5,
                s=85,
                zorder=4,
                label="Active threshold",
            )
            ax[1].set_xlabel("False positive rate (1 - specificity)", fontsize=9)
            ax[1].set_ylabel("True positive rate (sensitivity)", fontsize=9)
            ax[1].set_title("Held-out test ROC curve", fontsize=10.5, pad=10, loc="left")
            ax[1].legend(frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], fontsize=8, loc="lower right")

            plt.tight_layout(pad=1.6)
            st.pyplot(fig, width="stretch")
            plt.close(fig)

            if table and "points" in table:
                st.markdown(
                    '<div class="section-heading">Validation-chosen operating points</div>'
                    '<div class="subtle-note" style="margin-top:0;margin-bottom:0.75rem">'
                    "95% confidence intervals computed by resampling whole patients (cluster bootstrap, n=1,000)."
                    "</div>",
                    unsafe_allow_html=True,
                )
                rows = []
                for p in table["points"]:
                    rows.append(
                        {
                            "Operating point": p["name"],
                            "Threshold": f"{p['threshold']:.3f}",
                            "Val Sens": f"{p['val_sensitivity']:.3f}",
                            "Test Sens (95% CI)": f"{p['sensitivity']:.3f} ({p['ci']['sensitivity'][0]:.2f}–{p['ci']['sensitivity'][1]:.2f})",
                            "Test Spec (95% CI)": f"{p['specificity']:.3f} ({p['ci']['specificity'][0]:.2f}–{p['ci']['specificity'][1]:.2f})",
                            "PPV": f"{p['ppv']:.3f}",
                            "NPV": f"{p['npv']:.3f}",
                        }
                    )
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.markdown(
        """
        <div class="editorial-footer">
          <div>CBIS-DDSM Breast Lesion Classifier &middot; EfficientNet-B0 3-seed ensemble</div>
          <div>MIT License (code) &middot; Dataset via TCIA / NCI &middot; Research prototype only</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
