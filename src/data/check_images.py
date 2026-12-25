"""
Check: are any of the 'cropped' images actually binary ROI masks?
A mask is almost pure black/white; breast tissue has lots of gray in between.

Save as:  src/data/check_images.py
Run from the project root:  py src/data/check_images.py
Takes about 1-2 minutes.
"""
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "cbis-ddsm"
df = pd.read_csv(ROOT / "splits" / "full_annotated.csv")

# fraction of pixels that are neither near-black nor near-white (read at 1/4 size for speed)
mid = []
for p in tqdm(df["image_path"], desc="Checking images"):
    img = cv2.imread(str(DATA / p), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    mid.append(float(((img > 20) & (img < 235)).mean()) if img is not None else np.nan)
df["mid_frac"] = mid
df["mask_like"] = df["mid_frac"] < 0.02       # almost no gray -> looks like a mask
df["big_crop"] = (df["crop_h"] > 1500) | (df["crop_w"] > 1500)

print(f"\nUnreadable images: {int(df['mid_frac'].isna().sum())}")
print(f"Mask-like images among all crops: {int(df['mask_like'].sum())} / {len(df)}")
print("\nMask-like by split:")
print(df.groupby("split")["mask_like"].sum().to_string())
print("\nBig crops (>1500 px): how many are mask-like?")
print(pd.crosstab(df["big_crop"], df["mask_like"], rownames=["big_crop"], colnames=["mask_like"]).to_string())

# picture: up to 8 big crops, so we can look at them
sample = df[df["big_crop"]].sample(min(8, int(df["big_crop"].sum())), random_state=0)
fig, axes = plt.subplots(2, 4, figsize=(12, 7))
for ax in axes.ravel():
    ax.axis("off")
for ax, (_, r) in zip(axes.ravel(), sample.iterrows()):
    img = cv2.imread(str(DATA / r["image_path"]), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    ax.imshow(img, cmap="gray")
    ax.set_title(f"{r['crop_h']:.0f}x{r['crop_w']:.0f}  gray={r['mid_frac']:.2f}", fontsize=9)
out = ROOT / "outputs" / "figures" / "big_crops.png"
out.parent.mkdir(parents=True, exist_ok=True)
plt.tight_layout()
plt.savefig(out, dpi=110)
print(f"\nSaved a picture of big crops to: {out}")

df.to_csv(ROOT / "splits" / "image_check.csv", index=False)
