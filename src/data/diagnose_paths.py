from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
idx = pd.read_csv(ROOT / "data" / "image_index.csv")
info = pd.read_csv(ROOT / "data" / "cbis-ddsm" / "csv" / "dicom_info.csv")

pd.set_option("display.width", 200)


def short(p):
    """'.../<series>/<file>' -> '<last 6 chars of series>/<file>'"""
    parts = str(p).strip().split("/")
    return f"{parts[-2][-6:]}/{parts[-1]}" if len(parts) >= 2 else str(p)


same = (idx["crop_uid"] == idx["roi_uid"]).mean()
print(f"Rows where crop and ROI point to the SAME series folder: {same:.1%}")

print("\nHow many files does each series folder hold (per dicom_info)?")
print(info.groupby("SeriesInstanceUID").size().value_counts().to_string())

for i in [0, 1, 2]:
    r = idx.iloc[i]
    print("\n" + "=" * 60)
    print(f"Row {i}: {r['patient_id']}  {r['pathology']}")
    print("CSV cropped path :", short(r["cropped_image_file_path"]))
    print("CSV ROI mask path:", short(r["ROI_mask_file_path"]))
    sub = info[info["SeriesInstanceUID"].isin([r["crop_uid"], r["roi_uid"]])].copy()
    sub["series"] = sub["SeriesInstanceUID"].str[-6:]
    sub["dcm"] = sub["file_path"].str.split("/").str[-1]
    sub["jpg"] = sub["image_path"].str.split("/").str[-1]
    print(sub[["series", "SeriesDescription", "dcm", "jpg", "Rows", "Columns"]].to_string(index=False))
