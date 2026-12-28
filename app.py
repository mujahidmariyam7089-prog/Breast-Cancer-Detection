"""Interactive Streamlit web app for the CBIS-DDSM Breast Lesion Classifier.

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
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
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
        with st.spinner(f"Downloading {len(missing)} model file(s) from GitHub Releases (v1.0.0)..."):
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
        st.error(f"Could not download release assets from GitHub (`v1.0.0`): {exc}")
        return False
    return True

DEFAULT_PRESETS = {
    "Sensitivity >= 85% (val)": 0.269,
    "Youden optimal (val)": 0.375,
    "Sensitivity >= 90% (val)": 0.189,
    "Default (0.50)": 0.500,
    "Custom": None,
}


st.set_page_config(
    page_title="CBIS-DDSM Lesion Classifier (Research Prototype)",
    layout="wide",
)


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
    with st.spinner("Running ensemble inference..."):
        prob, per_model, rgb_vis, mean_cam = run_ensemble_inference(
            models, device, gray, use_flip=use_flip, compute_cam=compute_cam
        )

    flagged = prob >= threshold
    verdict = "FLAGGED (above threshold — possible malignancy)" if flagged else "BELOW THRESHOLD (predicted benign)"

    m1, m2, m3 = st.columns(3)
    m1.metric("Ensemble P(malignant)", f"{prob:.1%}")
    m2.metric("Active Threshold", f"{threshold:.3f}")
    if true_label is not None:
        m3.metric("Dataset Pathology", true_label)
    else:
        m3.metric("Classification", "Malignant" if flagged else "Benign")

    if flagged:
        st.error(f"**Result:** {verdict} — research output only, not a medical diagnosis.")
    else:
        st.success(f"**Result:** {verdict} — research output only, not a medical diagnosis.")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Original Crop**")
        st.image(gray, clamp=True, width="stretch")
    with c2:
        st.markdown("**Model Input (224x224)**")
        st.image(rgb_vis, clamp=True, width="stretch")
    with c3:
        st.markdown("**Grad-CAM Heatmap (ensemble avg)**")
        if mean_cam is not None:
            overlay = show_cam_on_image(
                rgb_vis.astype(np.float32),
                mean_cam.astype(np.float32),
                use_rgb=True,
                image_weight=1.0 - cam_weight,
            )
            st.image(overlay, width="stretch")
            ef = edge_fraction(mean_cam)
            st.caption(
                f"Outer-20% border attention: **{ef:.0%}** "
                "(flat uniform heatmap ≈ 63%; heatmaps show model focus, not clinical proof)."
            )
        else:
            st.info("Enable Grad-CAM in the sidebar to inspect heatmap overlays.")

    with st.expander("Per-model probabilities"):
        df_pm = pd.DataFrame(per_model)
        st.dataframe(df_pm, hide_index=True, width="stretch")
        fig, ax = plt.subplots(figsize=(6, 2.2))
        ax.barh(df_pm["Model"], df_pm["P(malignant)"], color="#4c78a8")
        ax.axvline(threshold, color="crimson", ls="--", label=f"Threshold ({threshold:.3f})")
        ax.axvline(prob, color="#2ca02c", ls="-", label=f"Ensemble ({prob:.3f})")
        ax.set_xlim(0, 1)
        ax.set_xlabel("P(malignant)")
        ax.legend(loc="lower right", fontsize=8)
        plt.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)


def main():
    st.title("CBIS-DDSM Breast Lesion Classifier")
    st.caption("Interactive research viewer for cropped mammogram lesion images (EfficientNet-B0 ensemble)")

    st.warning(
        "**Research prototype — NOT for clinical or diagnostic use.** "
        "This model only analyzes **cropped mammogram X-ray images** (like CBIS-DDSM). "
        "A normal webcam, phone camera, or screen sensor **cannot** detect breast cancer and is intentionally not used as a live diagnostic sensor."
    )

    if not ensure_release_assets():
        return

    models, device = load_ensemble()
    if not models:
        st.error(
            "No trained EfficientNet-B0 checkpoints found under "
            "`outputs/kaggle_exp/exp_stretch_s*/*/best_model.pt` or `outputs/models/transfer_efficientnet_b0_*/best_model.pt`."
        )
        return

    with st.sidebar:
        st.header("Controls")
        preset_name = st.selectbox(
            "Threshold operating point",
            options=list(DEFAULT_PRESETS.keys()),
            index=0,
            help="Presets were chosen on the validation set only (see Threshold & ROC Explorer tab).",
        )
        if DEFAULT_PRESETS[preset_name] is not None:
            threshold = float(DEFAULT_PRESETS[preset_name])
            st.caption(f"Using validation-chosen threshold: **{threshold:.3f}**")
        else:
            threshold = st.slider("Custom threshold", 0.01, 0.99, 0.269, 0.005)

        use_flip = st.checkbox("Horizontal-flip averaging (TTA)", value=True)
        compute_cam = st.checkbox("Show Grad-CAM heatmap overlay", value=True)
        cam_weight = st.slider("Heatmap opacity", 0.1, 0.9, 0.5, 0.05, disabled=not compute_cam)

        st.divider()
        st.markdown(f"**Device:** `{device}`")
        st.markdown(f"**Loaded models:** {len(models)}")
        for m in models:
            auc_str = f"val AUC {m['val_auc']:.3f}" if isinstance(m["val_auc"], (int, float)) else ""
            st.caption(f"- `{m['name']}` ({m['backbone']}, {m['resize_mode']}, {m['img_size']}px) {auc_str}")

    tab_upload, tab_test, tab_roc = st.tabs(
        ["Upload Mammogram Crop", "Test Set Explorer", "Threshold & ROC Explorer"]
    )

    with tab_upload:
        st.markdown(
            "Upload a **grayscale cropped mammogram lesion image** (`.jpg`, `.jpeg`, `.png`). "
            "The model expects a crop around a lesion, not a full-resolution mammogram or camera photo."
        )
        uploaded = st.file_uploader("Choose a mammogram crop image", type=["jpg", "jpeg", "png"])
        if uploaded is not None:
            pil_img = Image.open(uploaded).convert("RGB")
            rgb = np.array(pil_img)
            spread = check_is_color_like(rgb)
            if spread > 12.0:
                st.warning(
                    "This image has noticeable color variation (does not look like a grayscale mammogram X-ray). "
                    "Predictions on non-mammogram photos or webcam images are **meaningless**."
                )
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            st.caption(f"Image size: {gray.shape[1]} × {gray.shape[0]} px")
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
            st.error(f"Could not find test metadata at `{FULL_CSV}`.")
        else:
            f1, f2, f3 = st.columns([1, 1, 1])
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
                st.info("No test images match those filters.")
            else:
                if "test_pick_idx" not in st.session_state:
                    st.session_state.test_pick_idx = 0
                if f3.button("Pick random test image"):
                    rng = np.random.default_rng()
                    st.session_state.test_pick_idx = int(rng.integers(0, len(filtered)))

                max_idx = len(filtered) - 1
                default_idx = min(st.session_state.test_pick_idx, max_idx)
                idx = st.slider(
                    f"Select test image (0 to {max_idx}, {len(filtered)} matches)",
                    0,
                    max_idx,
                    default_idx,
                )
                st.session_state.test_pick_idx = idx
                row = filtered.iloc[idx]

                img_path = DATA_ROOT / str(row["image_path"])
                meta_cols = [
                    "patient_id",
                    "abnormality_type",
                    "left_or_right_breast",
                    "image_view",
                    "breast_density",
                    "crop_h",
                    "crop_w",
                ]
                meta = {c: row.get(c) for c in meta_cols if c in row.index}
                st.caption(" | ".join(f"**{k}:** {v}" for k, v in meta.items()))

                if not img_path.exists():
                    st.error(f"Image file not found on disk: `{img_path}`")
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
            st.info(
                "No saved ensemble predictions found at `outputs/ensemble/ensemble_probs.npz`. "
                "Run `py src/evaluation/ensemble_predict.py` first."
            )
        else:
            pv, pt, yv, yt = probs["val"], probs["test"], probs["yv"], probs["yt"]
            val_auc = roc_auc_score(yv, pv)
            test_auc = roc_auc_score(yt, pt)

            tp, fp, fn, tn = confusion_counts(yt, pt, threshold)
            r = rates(tp, fp, fn, tn)
            vs = rates(*confusion_counts(yv, pv, threshold))["sensitivity"]

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Test ROC-AUC", f"{test_auc:.3f}")
            k2.metric("Val ROC-AUC", f"{val_auc:.3f}")
            k3.metric("Test Sensitivity", f"{r['sensitivity']:.3f}")
            k4.metric("Test Specificity", f"{r['specificity']:.3f}")
            k5.metric("Val Sensitivity", f"{vs:.3f}")

            st.caption(
                f"At threshold **{threshold:.3f}** on test set (n={len(yt)}): "
                f"TP={tp}, FP={fp}, FN={fn}, TN={tn} | PPV={r['ppv']:.3f}, NPV={r['npv']:.3f}. "
                "Note: PPV/NPV depend on this dataset's ~44% test malignancy prevalence."
            )

            grid = np.linspace(0, 1, 201)
            sens_v = [rates(*confusion_counts(yv, pv, t))["sensitivity"] for t in grid]
            spec_v = [rates(*confusion_counts(yv, pv, t))["specificity"] for t in grid]
            fpr, tpr, _ = roc_curve(yt, pt)

            fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
            ax[0].plot(grid, sens_v, label="Sensitivity (val)")
            ax[0].plot(grid, spec_v, label="Specificity (val)")
            ax[0].axvline(threshold, color="crimson", ls="--", label=f"Current ({threshold:.3f})")
            ax[0].set(xlabel="Threshold", ylabel="Rate", title="Validation set threshold trade-off")
            ax[0].legend(fontsize=8)
            ax[0].grid(alpha=0.3)

            ax[1].plot(fpr, tpr, label=f"Test ROC (AUC {test_auc:.3f})")
            ax[1].plot([0, 1], [0, 1], "k--", alpha=0.4)
            ax[1].scatter([1 - r["specificity"]], [r["sensitivity"]], color="crimson", s=65, zorder=4, label="Current threshold")
            ax[1].set(xlabel="False positive rate", ylabel="True positive rate", title="Held-out test ROC curve")
            ax[1].legend(fontsize=8)
            ax[1].grid(alpha=0.3)

            plt.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

            if table and "points" in table:
                st.subheader("Validation-chosen operating points (with patient-level 95% CIs)")
                rows = []
                for p in table["points"]:
                    rows.append(
                        {
                            "Operating point": p["name"],
                            "Threshold": round(p["threshold"], 3),
                            "Val Sens": round(p["val_sensitivity"], 3),
                            "Test Sens (95% CI)": f"{p['sensitivity']:.3f} ({p['ci']['sensitivity'][0]:.2f}–{p['ci']['sensitivity'][1]:.2f})",
                            "Test Spec (95% CI)": f"{p['specificity']:.3f} ({p['ci']['specificity'][0]:.2f}–{p['ci']['specificity'][1]:.2f})",
                            "PPV": round(p["ppv"], 3),
                            "NPV": round(p["npv"], 3),
                        }
                    )
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


if __name__ == "__main__":
    main()
