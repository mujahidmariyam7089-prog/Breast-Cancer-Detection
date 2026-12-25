"""
List every training run in outputs/models with its settings and best validation AUC.

Save as:  src/evaluation/list_runs.py
Run from the project root:  py src/evaluation/list_runs.py
"""
import json
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "outputs" / "models"

for run in sorted(RUNS.iterdir()):
    if not run.is_dir():
        continue
    print("=" * 60)
    print(run.name)

    cfg_file = run / "config.json"
    if cfg_file.exists():
        cfg = json.loads(cfg_file.read_text())
        print(f"  model: {cfg.get('model_type')}   epochs requested: {cfg.get('epochs')}   "
              f"batch: {cfg.get('batch_size')}   lr: {cfg.get('lr')}")

    ckpt_file = run / "best_model.pt"
    if ckpt_file.exists():
        saved = datetime.fromtimestamp(ckpt_file.stat().st_mtime).strftime("%d-%m %H:%M")
        try:
            ck = torch.load(ckpt_file, map_location="cpu", weights_only=False)
            print(f"  best epoch: {ck.get('epoch', 0) + 1}   best val AUC: {ck.get('val_auc', float('nan')):.4f}"
                  f"   (best model last saved {saved})")
        except Exception as e:
            print(f"  best_model.pt could not be read: {e}")
    else:
        print("  no best_model.pt (run crashed or was stopped before epoch 1 finished)")

    res_file = run / "results.json"
    if res_file.exists():
        res = json.loads(res_file.read_text())
        print(f"  FINISHED: test AUC {res.get('test_auc', float('nan')):.4f}")
    else:
        print("  not finished (no results.json: stopped early or still running)")
