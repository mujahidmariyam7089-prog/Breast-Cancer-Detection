"""
Stage 2 (fixed): link every CBIS-DDSM case row to its JPEG files.

Save as:  src/data/build_image_index.py   (replaces the previous version)
Run from the project root:  py src/data/build_image_index.py
Output: data/image_index.csv

Fix: a cropped lesion image and its ROI mask often sit in the SAME series folder
as two separate files. The mask has the size of the full mammogram (thousands of
pixels per side); the crop is small. So inside each row's folder(s) we take the
SMALLEST file as the crop and the LARGEST as the mask.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "cbis-ddsm"
CSV_DIR = DATA / "csv"
OUT = ROOT / "data" / "image_index.csv"

CASE_FILES = {
    "mass_train": "mass_case_description_train_set.csv",
    "mass_test": "mass_case_description_test_set.csv",
    "calc_train": "calc_case_description_train_set.csv",
    "calc_test": "calc_case_description_test_set.csv",
}


def series_uid(path):
    """'Patient/StudyUID/SeriesUID/000000.dcm' -> 'SeriesUID' (the folder holding the file)."""
    parts = str(path).strip().split("/")
    return parts[-2] if len(parts) >= 2 else None


def load_files_by_series():
    """Return {series_uid: [(rel_path, pixels, rows, cols), ...]} sorted smallest -> largest."""
    info = pd.read_csv(CSV_DIR / "dicom_info.csv")
    print(f"dicom_info.csv: {len(info)} rows")

    # 'CBIS-DDSM/jpeg/<series>/x.jpg' -> 'jpeg/<series>/x.jpg' (relative to data/cbis-ddsm)
    info["rel_path"] = info["image_path"].str.replace("CBIS-DDSM/", "", n=1, regex=False)
    info["exists"] = info["rel_path"].map(lambda p: (DATA / p).exists())
    info["pixels"] = info["Rows"] * info["Columns"]
    print(f"JPEG files found on disk: {int(info['exists'].sum())} / {len(info)}")

    info = info[info["exists"]]
    files_by_series = {}
    for uid, g in info.sort_values("pixels").groupby("SeriesInstanceUID"):
        files_by_series[uid] = list(zip(g["rel_path"], g["pixels"], g["Rows"], g["Columns"]))
    return files_by_series


def pick_crop_and_mask(files_by_series, crop_uid, roi_uid):
    """Smallest file in the row's folder(s) = crop, largest = mask."""
    files = []
    for uid in dict.fromkeys([crop_uid, roi_uid]):      # unique, keeps order
        files += files_by_series.get(uid, [])
    files.sort(key=lambda f: f[1])
    if len(files) < 2 or files[0][1] == files[-1][1]:
        return None, None
    return files[0], files[-1]


def pick_full(files_by_series, full_uid):
    files = files_by_series.get(full_uid, [])
    return files[-1] if files else None                 # largest image in that folder


def load_cases():
    frames = []
    for name, fname in CASE_FILES.items():
        fpath = CSV_DIR / fname
        if not fpath.exists():
            print(f"Missing: {fpath}")
            continue
        df = pd.read_csv(fpath)
        # unify names: 'breast density' and 'breast_density' become the same column
        df.columns = [c.strip().replace(" ", "_") for c in df.columns]
        df["original_split"] = name
        df["abnormality_type"] = "mass" if name.startswith("mass") else "calcification"
        frames.append(df)
        print(f"Loaded {fname}: {len(df)} rows")
    return pd.concat(frames, ignore_index=True)


def main():
    files_by_series = load_files_by_series()
    df = load_cases()

    required = ["patient_id", "pathology", "image_file_path",
                "cropped_image_file_path", "ROI_mask_file_path"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(f"Expected columns not found: {missing}\nColumns are: {list(df.columns)}")

    df["full_uid"] = df["image_file_path"].map(series_uid)
    df["crop_uid"] = df["cropped_image_file_path"].map(series_uid)
    df["roi_uid"] = df["ROI_mask_file_path"].map(series_uid)

    crops, masks, fulls = [], [], []
    for full_uid, crop_uid, roi_uid in zip(df["full_uid"], df["crop_uid"], df["roi_uid"]):
        c, m = pick_crop_and_mask(files_by_series, crop_uid, roi_uid)
        crops.append(c)
        masks.append(m)
        fulls.append(pick_full(files_by_series, full_uid))

    df["crop_path"] = [c[0] if c else None for c in crops]
    df["crop_h"] = [c[2] if c else None for c in crops]
    df["crop_w"] = [c[3] if c else None for c in crops]
    df["roi_path"] = [m[0] if m else None for m in masks]
    df["roi_h"] = [m[2] if m else None for m in masks]
    df["roi_w"] = [m[3] if m else None for m in masks]
    df["full_path"] = [f[0] if f else None for f in fulls]
    for prefix in ["full", "crop", "roi"]:
        df[f"{prefix}_exists"] = df[f"{prefix}_path"].notna()

    # Default image for training: the cropped lesion.
    df["image_path"] = df["crop_path"]

    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    print(f"Total rows:               {len(df)}")
    print(f"Unique patients:          {df['patient_id'].nunique()}")
    print(f"Cropped image found:      {int(df['crop_exists'].sum())}")
    print(f"Full mammogram found:     {int(df['full_exists'].sum())}")
    print(f"ROI mask found:           {int(df['roi_exists'].sum())}")

    # Sanity checks: crops should be small, masks should be large
    ok = df[df["crop_exists"]]
    print("\nSanity check (image sizes in pixels):")
    print(f"  Crop height   median {ok['crop_h'].median():.0f}   max {ok['crop_h'].max():.0f}")
    print(f"  Crop width    median {ok['crop_w'].median():.0f}   max {ok['crop_w'].max():.0f}")
    print(f"  Mask height   median {ok['roi_h'].median():.0f}   min {ok['roi_h'].min():.0f}")
    print(f"  Mask width    median {ok['roi_w'].median():.0f}   min {ok['roi_w'].min():.0f}")
    big = int(((ok["crop_h"] > 1500) | (ok["crop_w"] > 1500)).sum())
    print(f"  Crops larger than 1500 px on a side (suspicious): {big}")

    print("\nPathology counts:")
    print(df["pathology"].value_counts())

    train_p = set(df[df.original_split.str.endswith("train")]["patient_id"])
    test_p = set(df[df.original_split.str.endswith("test")]["patient_id"])
    print(f"\nPatients in BOTH official train and test: {len(train_p & test_p)}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()
