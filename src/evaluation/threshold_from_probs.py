"""
Threshold analysis from saved ensemble predictions (no model or GPU needed).

Save as:  src/evaluation/threshold_from_probs.py
Put ensemble_probs.npz (downloaded from Kaggle) in:  outputs/ensemble/
Run from the project root:
  py src/evaluation/threshold_from_probs.py --probs outputs/ensemble/ensemble_probs.npz

Thresholds are chosen on VALIDATION predictions only, then applied unchanged to the TEST set.
Confidence intervals resample whole patients.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import threshold_analysis as ta  # reuse the tested helper functions


def main(args):
    d = np.load(args.probs, allow_pickle=True)
    pv, pt, yv, yt = d["val"], d["test"], d["yv"], d["yt"]
    test_patients = d["test_patients"]

    points = [("Default 0.50", 0.5), ("Youden (val)", ta.youden_threshold(yv, pv))]
    for s in args.targets:
        points.append((f"Sens >= {int(s * 100)}% (val)", ta.threshold_for_sensitivity(yv, pv, s)))
    thresholds = [t for _, t in points]

    auc = roc_auc_score(yt, pt)
    auc_ci, ci_list = ta.cluster_bootstrap(yt, pt, test_patients, thresholds, args.n_boot)
    print(f"TEST ROC-AUC: {auc:.3f}  (95% CI {auc_ci[0]:.3f} to {auc_ci[1]:.3f}, resampling patients)")
    print(f"VAL  ROC-AUC: {roc_auc_score(yv, pv):.3f}\n")

    header = f"{'Operating point':<22}{'Thr':>6}{'ValSens':>9}{'TestSens (95% CI)':>26}{'TestSpec (95% CI)':>26}{'PPV':>7}{'NPV':>7}"
    print(header)
    print("-" * len(header))
    results = []
    for (name, t), ci in zip(points, ci_list):
        tp, fp, fn, tn = ta.confusion_counts(yt, pt, t)
        r = ta.rates(tp, fp, fn, tn)
        vs = ta.rates(*ta.confusion_counts(yv, pv, t))["sensitivity"]
        sens = f"{r['sensitivity']:.3f} ({ci['sensitivity'][0]:.2f}-{ci['sensitivity'][1]:.2f})"
        spec = f"{r['specificity']:.3f} ({ci['specificity'][0]:.2f}-{ci['specificity'][1]:.2f})"
        print(f"{name:<22}{t:>6.3f}{vs:>9.3f}{sens:>26}{spec:>26}{r['ppv']:>7.3f}{r['npv']:>7.3f}")
        results.append({"name": name, "threshold": t, "val_sensitivity": vs,
                        "tp": tp, "fp": fp, "fn": fn, "tn": tn, **r,
                        "ci": {k: list(v) for k, v in ci.items()}})

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "threshold_results_ensemble.json", "w") as f:
        json.dump({"test_auc": float(auc), "test_auc_ci": list(auc_ci), "points": results}, f, indent=2)
    print(f"\nSaved: {out / 'threshold_results_ensemble.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", required=True)
    ap.add_argument("--targets", type=float, nargs="+", default=[0.85, 0.90])
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--output_dir", default=str(ROOT / "outputs" / "figures" / "threshold_ensemble"))
    main(ap.parse_args())
