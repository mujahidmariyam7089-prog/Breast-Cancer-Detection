"""
Rebuild the ensemble predictions on your own PC (CPU is fine, takes a few minutes).

Save as:  src/evaluation/ensemble_predict.py
Run from the project root:  py src/evaluation/ensemble_predict.py

Loads every checkpoint matching --ckpt_glob, predicts validation and test images
(averaging each prediction with a horizontally flipped copy), averages the models,
and saves outputs/ensemble/ensemble_probs.npz for threshold_from_probs.py.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]


def predict(model, dataset, device, flip):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    out = []
    with torch.no_grad():
        for x, _, _ in DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0):
            x = x.to(device)
            p = F.softmax(model(x), dim=1)[:, 1]
            if flip:
                p = (p + F.softmax(model(torch.flip(x, dims=[3])), dim=1)[:, 1]) / 2
            out.append(p.cpu().numpy())
    return np.concatenate(out)


def main(args):
    import torch

    sys.path.insert(0, str(ROOT / "src"))
    from data.dataset import CBISDDSMDataset
    from models.baseline_cnn import get_model

    ckpts = sorted(ROOT.glob(args.ckpt_glob))
    if not ckpts:
        raise SystemExit(f"No checkpoints found for: {args.ckpt_glob}")
    print(f"Found {len(ckpts)} checkpoints:")
    for c in ckpts:
        print("  ", c.relative_to(ROOT))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_ds = CBISDDSMDataset(args.split_file, args.data_root, "val", resize_mode="stretch")
    test_ds = CBISDDSMDataset(args.split_file, args.data_root, "test", resize_mode="stretch")
    yv, yt = val_ds.df["label"].values, test_ds.df["label"].values

    val_all, test_all = [], []
    for c in ckpts:
        ck = torch.load(c, map_location=device, weights_only=False)
        cfg = ck.get("config", {})
        if cfg.get("resize_mode", "stretch") != "stretch":
            raise SystemExit(f"{c.name}: trained with resize_mode={cfg.get('resize_mode')}, expected stretch")
        model = get_model(model_type="transfer", backbone=cfg.get("backbone", "efficientnet_b0"),
                          num_classes=2, pretrained=False, freeze_backbone=False,
                          dropout=cfg.get("dropout", 0.3)).to(device)
        model.load_state_dict(ck["model_state_dict"])
        model.eval()
        pv, pt = predict(model, val_ds, device, True), predict(model, test_ds, device, True)
        val_all.append(pv)
        test_all.append(pt)
        print(f"{c.parent.parent.name}: val AUC {roc_auc_score(yv, pv):.3f} | test AUC {roc_auc_score(yt, pt):.3f}  (with flip)")

    pv, pt = np.mean(val_all, axis=0), np.mean(test_all, axis=0)
    print(f"\nENSEMBLE + flip: val AUC {roc_auc_score(yv, pv):.3f} | test AUC {roc_auc_score(yt, pt):.3f}")
    print("(On Kaggle this gave val 0.814 | test 0.792; tiny differences are normal.)")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, val=pv, test=pt, yv=yv, yt=yt,
             val_patients=val_ds.df["patient_id"].values,
             test_patients=test_ds.df["patient_id"].values,
             val_each=np.array(val_all), test_each=np.array(test_all))
    print(f"Saved: {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_glob", default="outputs/kaggle_exp/exp_stretch_s*/*/best_model.pt")
    ap.add_argument("--split_file", default=str(ROOT / "splits" / "patient_splits.csv"))
    ap.add_argument("--data_root", default=str(ROOT / "data" / "cbis-ddsm"))
    ap.add_argument("--output", default=str(ROOT / "outputs" / "ensemble" / "ensemble_probs.npz"))
    main(ap.parse_args())
