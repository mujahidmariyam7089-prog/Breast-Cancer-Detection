import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "data" / "image_index.csv"
OUT_DIR = ROOT / "splits"
SEED = 42
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15   # test gets the remaining 15%


def main():
    df = pd.read_csv(INDEX)
    print(f"Rows in index: {len(df)}")

    # keep only rows whose cropped image exists on disk
    df = df[df["crop_exists"]].copy().reset_index(drop=True)
    print(f"Rows with a cropped image: {len(df)}")

    # binary label: malignant = 1, benign (with or without callback) = 0
    df["label"] = (df["pathology"].str.upper().str.strip() == "MALIGNANT").astype(int)

    # shuffle the unique patients with a fixed seed, then cut into three groups
    patients = np.array(sorted(df["patient_id"].unique()))
    rng = np.random.default_rng(SEED)
    rng.shuffle(patients)
    n = len(patients)
    n_train = int(n * TRAIN_FRAC)
    n_val = int(n * VAL_FRAC)

    split_of = {}
    for p in patients[:n_train]:
        split_of[p] = "train"
    for p in patients[n_train:n_train + n_val]:
        split_of[p] = "val"
    for p in patients[n_train + n_val:]:
        split_of[p] = "test"
    df["split"] = df["patient_id"].map(split_of)
    assert df["split"].notna().all()

    # check every pair of splits for shared patients
    groups = {s: set(df.loc[df["split"] == s, "patient_id"]) for s in ["train", "val", "test"]}
    for a, b in combinations(groups, 2):
        assert not (groups[a] & groups[b]), f"Patient overlap between {a} and {b}!"
    print("No patient appears in more than one split")

    # report
    summary = df.groupby("split").agg(
        rows=("label", "size"),
        patients=("patient_id", "nunique"),
        malignant_rate=("label", "mean"),
    ).reindex(["train", "val", "test"])
    print("\nSplit summary:")
    print(summary.round(3).to_string())
    print("\nBy abnormality type:")
    print(pd.crosstab(df["split"], df["abnormality_type"]).reindex(["train", "val", "test"]))
    print("\nBy pathology:")
    print(pd.crosstab(df["split"], df["pathology"]).reindex(["train", "val", "test"]))

    rates = summary["malignant_rate"]
    if rates.max() - rates.min() > 0.05:
        print("\nNote: malignant rate differs by more than 5 points across splits.")

    # save
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df[["patient_id", "split"]].drop_duplicates().sort_values("patient_id").to_csv(
        OUT_DIR / "patient_splits.csv", index=False)
    df.to_csv(OUT_DIR / "full_annotated.csv", index=False)
    with open(OUT_DIR / "split_info.json", "w") as f:
        json.dump({
            "seed": SEED,
            "fractions": [TRAIN_FRAC, VAL_FRAC, 1 - TRAIN_FRAC - VAL_FRAC],
            "n_patients": {s: len(p) for s, p in groups.items()},
            "n_rows": {s: int((df["split"] == s).sum()) for s in groups},
        }, f, indent=2)
    print(f"\nSaved to {OUT_DIR}: patient_splits.csv, full_annotated.csv, split_info.json")


if __name__ == "__main__":
    main()
