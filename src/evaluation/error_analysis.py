"""
Subgroup error analysis from saved ensemble (or single-model) predictions.

Run from the project root:
    py src/evaluation/error_analysis.py
    py src/evaluation/error_analysis.py --probs outputs/ensemble/ensemble_probs.npz
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]


def _safe_auc(y, p):
    return roc_auc_score(y, p) if len(set(y)) == 2 else float("nan")


def main(args):
    d = np.load(args.probs, allow_pickle=True)
    full = pd.read_csv(args.full_csv)
    test_df = full[full["split"] == "test"].reset_index(drop=True)
    val_df = full[full["split"] == "val"].reset_index(drop=True)

    if len(test_df) != len(d["yt"]) or not np.array_equal(test_df["label"].values, d["yt"]):
        raise SystemExit("Test split metadata does not align with saved probabilities.")
    if len(val_df) != len(d["yv"]) or not np.array_equal(val_df["label"].values, d["yv"]):
        raise SystemExit("Validation split metadata does not align with saved probabilities.")

    test_df["prob"] = d["test"]
    val_df["prob"] = d["val"]
    test_df["max_side"] = test_df[["crop_h", "crop_w"]].max(axis=1)
    test_df["aspect"] = np.maximum(
        test_df["crop_h"] / test_df["crop_w"],
        test_df["crop_w"] / test_df["crop_h"],
    )

    print(
        f"OVERALL TEST  AUC: {roc_auc_score(test_df.label, test_df.prob):.3f} | "
        f"AP: {average_precision_score(test_df.label, test_df.prob):.3f} | "
        f"Brier: {brier_score_loss(test_df.label, test_df.prob):.3f} | "
        f"n={len(test_df)} (mal={int(test_df.label.sum())})"
    )
    print(
        f"OVERALL VAL   AUC: {roc_auc_score(val_df.label, val_df.prob):.3f} | "
        f"AP: {average_precision_score(val_df.label, val_df.prob):.3f} | "
        f"Brier: {brier_score_loss(val_df.label, val_df.prob):.3f} | "
        f"n={len(val_df)} (mal={int(val_df.label.sum())})\n"
    )

    print("=== BY ABNORMALITY TYPE (TEST) ===")
    for abn, g in test_df.groupby("abnormality_type"):
        print(
            f"  {abn:<14} n={len(g):3d}  mal={g.label.mean():.1%}  "
            f"AUC={_safe_auc(g.label, g.prob):.3f}  "
            f"AP={average_precision_score(g.label, g.prob):.3f}  mean_p={g.prob.mean():.3f}"
        )

    print("\n=== BY ABNORMALITY TYPE (VAL) ===")
    for abn, g in val_df.groupby("abnormality_type"):
        print(
            f"  {abn:<14} n={len(g):3d}  mal={g.label.mean():.1%}  "
            f"AUC={_safe_auc(g.label, g.prob):.3f}  mean_p={g.prob.mean():.3f}"
        )

    thr = args.threshold
    print(f"\n=== BY PATHOLOGY SUBCLASS (TEST, thr={thr:.3f}) ===")
    for p, g in test_df.groupby("pathology"):
        print(
            f"  {p:<25} n={len(g):3d}  mean_p={g.prob.mean():.3f}  med_p={g.prob.median():.3f}  "
            f">={thr:.3f}: {(g.prob >= thr).mean():.1%}  >=0.50: {(g.prob >= 0.50).mean():.1%}"
        )

    test_df["size_bin"] = pd.cut(test_df["max_side"], bins=[0, 250, 400, 600, 5000])
    print("\n=== BY CROP MAX SIDE (TEST) ===")
    for b, g in test_df.groupby("size_bin", observed=False):
        print(
            f"  {str(b):<14} n={len(g):3d}  mal={g.label.mean():.1%}  "
            f"AUC={_safe_auc(g.label, g.prob):.3f}  mass={(g.abnormality_type == 'mass').mean():.0%}"
        )

    print("\n=== BY ABNORMALITY x CROP SIZE (TEST) ===")
    for (abn, b), g in test_df.groupby(["abnormality_type", "size_bin"], observed=False):
        if len(g) >= 15 and g.label.nunique() == 2:
            print(
                f"  {abn:<14} {str(b):<14} n={len(g):3d}  "
                f"mal={g.label.mean():.1%}  AUC={_safe_auc(g.label, g.prob):.3f}"
            )

    print("\n=== BY BREAST DENSITY (TEST) ===")
    for den, g in test_df.groupby("breast_density"):
        print(
            f"  density {den}      n={len(g):3d}  mal={g.label.mean():.1%}  "
            f"AUC={_safe_auc(g.label, g.prob):.3f}"
        )

    print("\n=== BY SUBTLETY (TEST) ===")
    for s, g in test_df.groupby("subtlety"):
        print(
            f"  subtlety {s}     n={len(g):3d}  mal={g.label.mean():.1%}  "
            f"AUC={_safe_auc(g.label, g.prob):.3f}"
        )

    test_df["ar_bin"] = pd.cut(test_df["aspect"], bins=[1.0, 1.2, 1.5, 10.0], include_lowest=True)
    print("\n=== BY ASPECT RATIO (TEST) ===")
    for b, g in test_df.groupby("ar_bin", observed=False):
        print(
            f"  {str(b):<14} n={len(g):3d}  mal={g.label.mean():.1%}  "
            f"AUC={_safe_auc(g.label, g.prob):.3f}"
        )

    test_df["p_bin"] = pd.cut(test_df["prob"], bins=np.linspace(0, 1, 6), include_lowest=True)
    print("\n=== CALIBRATION CHECK (TEST) ===")
    for b, g in test_df.groupby("p_bin", observed=False):
        if len(g):
            print(
                f"  {str(b):<14} n={len(g):3d}  mean_pred={g.prob.mean():.3f}  "
                f"actual_mal={g.label.mean():.3f}"
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", default=str(ROOT / "outputs" / "ensemble" / "ensemble_probs.npz"))
    ap.add_argument("--full_csv", default=str(ROOT / "splits" / "full_annotated.csv"))
    ap.add_argument("--threshold", type=float, default=0.269)
    main(ap.parse_args())
