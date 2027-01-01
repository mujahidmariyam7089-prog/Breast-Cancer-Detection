"""
Threshold analysis: pick decision thresholds on the VALIDATION set, report on the TEST set.

Save as:  src/evaluation/threshold_analysis.py
Run from the project root:
  py src/evaluation/threshold_analysis.py --model_path kaggle_results/outputs/models/transfer_efficientnet_b0_20261223_105707/best_model.pt

Why: at the default 0.5 threshold the model misses many malignant cases (low sensitivity).
Choosing the threshold on validation data (never on test) and then reporting test results
at that fixed threshold is the honest way to trade specificity for sensitivity.
Confidence intervals resample whole PATIENTS, because one patient can have several images.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[2]


# ---------- pure numpy helpers (no torch needed) ----------

def confusion_counts(y, p, t):
    pred = p >= t
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return tp, fp, fn, tn


def rates(tp, fp, fn, tn):
    div = lambda a, b: a / b if b else float("nan")
    return {
        "sensitivity": div(tp, tp + fn),
        "specificity": div(tn, tn + fp),
        "ppv": div(tp, tp + fp),
        "npv": div(tn, tn + fn),
    }


def threshold_for_sensitivity(y, p, target):
    """Highest threshold whose sensitivity on (y, p) is at least `target`."""
    fpr, tpr, thr = roc_curve(y, p)
    i = np.where(tpr >= target)[0][0]
    return float(thr[i])


def youden_threshold(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def cluster_bootstrap(y, p, patient_ids, thresholds, n_boot=1000, seed=42):
    """Resample patients (with all their images). Returns CIs for AUC and each threshold's rates."""
    rng = np.random.default_rng(seed)
    groups = {}
    for i, g in enumerate(patient_ids):
        groups.setdefault(g, []).append(i)
    members = [np.array(v) for v in groups.values()]

    aucs = []
    per_t = [{k: [] for k in ("sensitivity", "specificity", "ppv", "npv")} for _ in thresholds]
    for _ in range(n_boot):
        pick = rng.integers(0, len(members), len(members))
        idx = np.concatenate([members[j] for j in pick])
        yb, pb = y[idx], p[idx]
        if yb.min() == yb.max():
            continue
        aucs.append(roc_auc_score(yb, pb))
        for k, t in enumerate(thresholds):
            r = rates(*confusion_counts(yb, pb, t))
            for name, val in r.items():
                per_t[k][name].append(val)

    ci = lambda v: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
    return ci(aucs), [{name: ci(v) for name, v in d.items()} for d in per_t]


# ---------- model / data (needs torch) ----------

def predict(model, dataset, device):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    probs, labels = [], []
    model.eval()
    with torch.no_grad():
        for images, y, _ in loader:
            out = model(images.to(device))
            probs.extend(F.softmax(out, dim=1)[:, 1].cpu().numpy())
            labels.extend(y.numpy())
    return np.array(probs), np.array(labels)


def main(args):
    import torch

    sys.path.insert(0, str(ROOT / "src"))
    from data.dataset import CBISDDSMDataset
    from models.baseline_cnn import get_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.model_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = get_model(
        model_type=cfg.get("model_type", "transfer"),
        backbone=cfg.get("backbone", "resnet50"),
        num_classes=cfg.get("num_classes", 2),
        pretrained=False,
        freeze_backbone=False,
        dropout=cfg.get("dropout", 0.3),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Loaded {cfg.get('model_type', 'transfer')} ({cfg.get('backbone')}) from epoch {ckpt.get('epoch', 0) + 1}")

    mode = cfg.get("resize_mode", "stretch")
    img_size = int(cfg.get("img_size", 224))
    use_clahe = bool(cfg.get("clahe", False))
    print(f"Input config: {img_size}x{img_size}, resize_mode={mode}, clahe={use_clahe}")
    val_ds = CBISDDSMDataset(
        args.split_file, args.data_root, "val",
        target_size=(img_size, img_size), resize_mode=mode, use_clahe=use_clahe,
    )
    test_ds = CBISDDSMDataset(
        args.split_file, args.data_root, "test",
        target_size=(img_size, img_size), resize_mode=mode, use_clahe=use_clahe,
    )
    pv, yv = predict(model, val_ds, device)
    pt, yt = predict(model, test_ds, device)
    test_patients = test_ds.df["patient_id"].values

    # operating points: thresholds are chosen on VALIDATION only
    points = [("Default 0.50", 0.5), ("Youden (val)", youden_threshold(yv, pv))]
    for s in args.targets:
        points.append((f"Sens >= {int(s * 100)}% (val)", threshold_for_sensitivity(yv, pv, s)))
    thresholds = [t for _, t in points]

    print("Computing patient-level bootstrap CIs...")
    auc_ci, ci_list = cluster_bootstrap(yt, pt, test_patients, thresholds, args.n_boot)
    auc = roc_auc_score(yt, pt)
    print(f"\nTEST ROC-AUC: {auc:.3f}  (95% CI {auc_ci[0]:.3f} to {auc_ci[1]:.3f}, resampling patients)")
    print(f"VAL  ROC-AUC: {roc_auc_score(yv, pv):.3f}\n")

    header = f"{'Operating point':<22}{'Thr':>6}{'ValSens':>9}{'TestSens (95% CI)':>26}{'TestSpec (95% CI)':>26}{'PPV':>7}{'NPV':>7}"
    print(header)
    print("-" * len(header))
    results = []
    for (name, t), ci in zip(points, ci_list):
        tp, fp, fn, tn = confusion_counts(yt, pt, t)
        r = rates(tp, fp, fn, tn)
        vs = rates(*confusion_counts(yv, pv, t))["sensitivity"]
        sens = f"{r['sensitivity']:.3f} ({ci['sensitivity'][0]:.2f}-{ci['sensitivity'][1]:.2f})"
        spec = f"{r['specificity']:.3f} ({ci['specificity'][0]:.2f}-{ci['specificity'][1]:.2f})"
        print(f"{name:<22}{t:>6.3f}{vs:>9.3f}{sens:>26}{spec:>26}{r['ppv']:>7.3f}{r['npv']:>7.3f}")
        results.append({"name": name, "threshold": t, "val_sensitivity": vs,
                        "tp": tp, "fp": fp, "fn": fn, "tn": tn, **r,
                        "ci": {k: list(v) for k, v in ci.items()}})

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "threshold_results.json", "w") as f:
        json.dump({"test_auc": float(auc), "test_auc_ci": list(auc_ci), "points": results}, f, indent=2)

    # figure: sensitivity/specificity vs threshold (validation) + test ROC with operating points
    grid = np.linspace(0, 1, 201)
    sens_v = [rates(*confusion_counts(yv, pv, t))["sensitivity"] for t in grid]
    spec_v = [rates(*confusion_counts(yv, pv, t))["specificity"] for t in grid]
    fpr, tpr, _ = roc_curve(yt, pt)
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].plot(grid, sens_v, label="Sensitivity")
    ax[0].plot(grid, spec_v, label="Specificity")
    for name, t in points[1:]:
        ax[0].axvline(t, ls="--", alpha=0.4)
    ax[0].set(xlabel="Threshold", ylabel="Rate", title="Validation set: choosing a threshold")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    ax[1].plot(fpr, tpr, label=f"Test ROC (AUC {auc:.3f})")
    ax[1].plot([0, 1], [0, 1], "k--", alpha=0.4)
    for r in results:
        ax[1].scatter(1 - r["specificity"], r["sensitivity"], zorder=3, label=r["name"])
    ax[1].set(xlabel="False positive rate", ylabel="True positive rate", title="Test set operating points")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / "threshold_analysis.png", dpi=130)
    print(f"\nSaved results and figure to: {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--split_file", default=str(ROOT / "splits" / "patient_splits.csv"))
    ap.add_argument("--data_root", default=str(ROOT / "data" / "cbis-ddsm"))
    ap.add_argument("--targets", type=float, nargs="+", default=[0.85, 0.90])
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--output_dir", default=str(ROOT / "outputs" / "figures" / "threshold_effnet_b0"))
    main(ap.parse_args())
