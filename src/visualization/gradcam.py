"""
Grad-CAM heatmaps for the trained model.

Save as:  src/visualization/gradcam.py
Run from the project root:
  py src/visualization/gradcam.py --model_path kaggle_results/outputs/models/transfer_efficientnet_b0_20261223_105707/best_model.pt

Shows, for test images, which regions pushed the model toward "malignant".
Examples are drawn from four groups (true positive, true negative, false negative,
false positive). By default they are picked AT RANDOM (fixed seed), not hand-picked.
Heatmaps show where the model looked; they are not proof of correct reasoning.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


# ---------- pure numpy helpers ----------

def pick_examples(probs, labels, k, threshold, mode, seed):
    """Return {group name: [indices]} for the four outcome groups."""
    pred = (probs >= threshold).astype(int)
    groups = {
        "True positive (malignant, flagged)": (labels == 1) & (pred == 1),
        "True negative (benign, cleared)": (labels == 0) & (pred == 0),
        "False negative (malignant, missed)": (labels == 1) & (pred == 0),
        "False positive (benign, flagged)": (labels == 0) & (pred == 1),
    }
    rng = np.random.default_rng(seed)
    out = {}
    for name, mask in groups.items():
        idx = np.where(mask)[0]
        if mode == "confident":
            idx = idx[np.argsort(-np.abs(probs[idx] - threshold))][:k]
        else:
            idx = rng.permutation(idx)[:k]
        out[name] = [int(i) for i in idx]
    return out


def edge_fraction(cam, border=0.2):
    """Share of heatmap mass in the outer frame (border = fraction of side on each edge)."""
    h, w = cam.shape
    bh, bw = int(h * border), int(w * border)
    inner = np.zeros((h, w), dtype=bool)
    inner[bh:h - bh, bw:w - bw] = True
    total = cam.sum()
    return float(cam[~inner].sum() / total) if total > 0 else float("nan")


def get_target_layer(model):
    bb = model.backbone
    if hasattr(bb, "bn2"):          # EfficientNet: last feature map before pooling
        return bb.bn2
    if hasattr(bb, "layer4"):       # ResNet
        return bb.layer4[-1]
    if hasattr(bb, "blocks"):
        return bb.blocks[-1]
    raise ValueError("Unknown backbone: pick a target layer by hand")


# ---------- main (needs torch + grad-cam) ----------

def main(args):
    import torch
    import torch.nn.functional as F
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    sys.path.insert(0, str(ROOT / "src"))
    from data.dataset import CBISDDSMDataset, IMAGENET_MEAN, IMAGENET_STD
    from models.baseline_cnn import get_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.model_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    if cfg.get("model_type", "transfer") != "transfer":
        raise SystemExit("This script supports the transfer-learning models (efficientnet / resnet).")
    model = get_model(
        model_type="transfer",
        backbone=cfg.get("backbone", "resnet50"),
        num_classes=cfg.get("num_classes", 2),
        pretrained=False,
        freeze_backbone=False,
        dropout=cfg.get("dropout", 0.3),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    img_size = int(cfg.get("img_size", 224))
    resize_mode = cfg.get("resize_mode", "stretch")
    use_clahe = bool(cfg.get("clahe", False))
    print(f"Loaded {cfg.get('backbone')} from epoch {ckpt.get('epoch', 0) + 1} ({img_size}px, {resize_mode}, clahe={use_clahe})")

    ds = CBISDDSMDataset(
        args.split_file, args.data_root, "test",
        target_size=(img_size, img_size), resize_mode=resize_mode, use_clahe=use_clahe,
    )

    # 1) predictions for the whole test set
    probs, labels = [], []
    with torch.no_grad():
        for i in range(0, len(ds), 32):
            batch = [ds[j] for j in range(i, min(i + 32, len(ds)))]
            x = torch.stack([b[0] for b in batch]).to(device)
            probs.extend(F.softmax(model(x), dim=1)[:, 1].cpu().numpy())
            labels.extend([int(b[1]) for b in batch])
    probs, labels = np.array(probs), np.array(labels)
    print(f"Predicted {len(ds)} test images (threshold {args.threshold})")

    layer = get_target_layer(model)
    mean = np.array(IMAGENET_MEAN).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD).reshape(1, 1, 3)

    def to_rgb(chw):
        img = np.transpose(chw, (1, 2, 0)) * std + mean
        return np.clip(img, 0, 1).astype(np.float32)

    with GradCAM(model=model, target_layers=[layer]) as cam:
        def cams_for(indices):
            results = []
            for s in range(0, len(indices), 8):
                chunk = indices[s:s + 8]
                x = torch.stack([ds[j][0] for j in chunk]).to(device)
                maps = cam(input_tensor=x, targets=[ClassifierOutputTarget(1)] * len(chunk))
                results.extend(zip(chunk, x.cpu().numpy(), maps))
            return results

        # 2) figure: 4 groups x k examples (crop + heatmap overlay)
        chosen = pick_examples(probs, labels, args.k, args.threshold, args.select, args.seed)
        k = args.k
        fig, axes = plt.subplots(4, 2 * k, figsize=(3.0 * 2 * k, 3.2 * 4))
        for ax in axes.ravel():
            ax.axis("off")
        for r, (name, idx) in enumerate(chosen.items()):
            fig.text(0.005, 1 - (r + 0.5) / 4, name, rotation=90, va="center", ha="left", fontsize=10)
            for c, (j, chw, cam_map) in enumerate(cams_for(idx)):
                rgb = to_rgb(chw)
                axes[r, 2 * c].imshow(rgb)
                axes[r, 2 * c].set_title("crop", fontsize=8)
                axes[r, 2 * c + 1].imshow(show_cam_on_image(rgb, cam_map, use_rgb=True, image_weight=0.5))
                axes[r, 2 * c + 1].set_title(f"p(malignant)={probs[j]:.2f}", fontsize=8)
        plt.tight_layout(rect=(0.02, 0, 1, 1))
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        fig_path = out / "gradcam_grid.png"
        plt.savefig(fig_path, dpi=130)
        print(f"Saved figure: {fig_path}")

        # 3) quick numeric check: does the heatmap concentrate on the image border?
        rng = np.random.default_rng(args.seed)
        sample = rng.permutation(len(ds))[:args.n_stat].tolist()
        stat_cams = cams_for(sample)
        fracs = [edge_fraction(m) for _, _, m in stat_cams]
        expected_flat = edge_fraction(np.ones_like(stat_cams[0][2])) if stat_cams else float("nan")
        print(f"\nBorder check on {len(sample)} random test images:")
        print(f"  Mean share of heatmap in the outer 20% frame: {np.nanmean(fracs):.2f}")
        print(f"  (a perfectly flat heatmap at {img_size}x{img_size} gives about {expected_flat:.2f}; much higher means the model leans on the edges)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--split_file", default=str(ROOT / "splits" / "patient_splits.csv"))
    ap.add_argument("--data_root", default=str(ROOT / "data" / "cbis-ddsm"))
    ap.add_argument("--output_dir", default=str(ROOT / "outputs" / "figures" / "gradcam"))
    ap.add_argument("--k", type=int, default=3, help="examples per group")
    ap.add_argument("--select", choices=["random", "confident"], default="random")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--n_stat", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
