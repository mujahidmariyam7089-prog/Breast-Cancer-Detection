"""
List every training run under outputs/ (models/ and kaggle_exp/) with settings and AUCs.

Run from the project root:
    py src/evaluation/list_runs.py
"""
import json
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"

config_files = sorted(OUTPUTS.rglob("config.json")) if OUTPUTS.exists() else []
if not config_files:
    print(f"No runs found under {OUTPUTS}")
    raise SystemExit(0)

for cfg_file in config_files:
    run = cfg_file.parent
    rel = run.relative_to(ROOT)
    print("=" * 68)
    print(rel)

    cfg = json.loads(cfg_file.read_text())
    model_str = cfg.get("model_type")
    if model_str == "transfer":
        model_str = f"{model_str}/{cfg.get('backbone')}"
    print(
        f"  model: {model_str}   size: {cfg.get('img_size', 224)} ({cfg.get('resize_mode', 'stretch')})   "
        f"clahe: {cfg.get('clahe', False)}   seed: {cfg.get('seed', '?')}"
    )
    print(
        f"  epochs: {cfg.get('epochs')}   batch: {cfg.get('batch_size')}   "
        f"lr: {cfg.get('lr')}   sched: {cfg.get('scheduler', 'warm_restarts')}"
    )

    ckpt_file = run / "best_model.pt"
    if ckpt_file.exists():
        saved = datetime.fromtimestamp(ckpt_file.stat().st_mtime).strftime("%d-%m %H:%M")
        try:
            ck = torch.load(ckpt_file, map_location="cpu", weights_only=False)
            print(
                f"  best epoch: {ck.get('epoch', 0) + 1}   best val AUC: {ck.get('val_auc', float('nan')):.4f}"
                f"   (saved {saved})"
            )
        except Exception as e:
            print(f"  best_model.pt could not be read: {e}")
    else:
        print("  no best_model.pt (run crashed or stopped before epoch 1 finished)")

    res_file = run / "results.json"
    if res_file.exists():
        res = json.loads(res_file.read_text())
        print(f"  FINISHED: test AUC {res.get('test_auc', float('nan')):.4f}")
    else:
        print("  not finished (no results.json)")
