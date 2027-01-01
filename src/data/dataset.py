"""
Stage 4a: PyTorch Dataset for CBIS-DDSM cropped lesion images.

Save as:  src/data/dataset.py   (replaces the old version)
Smoke test from the project root:  py src/data/dataset.py
"""
import random
from pathlib import Path
from typing import Callable, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPLIT_FILE = ROOT / "splits" / "patient_splits.csv"
DEFAULT_DATA_ROOT = ROOT / "data" / "cbis-ddsm"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class CBISDDSMDataset(Dataset):
    """One item = one cropped lesion image, its label (0 benign / 1 malignant), and its path."""

    def __init__(
        self,
        split_file=DEFAULT_SPLIT_FILE,
        data_root=DEFAULT_DATA_ROOT,
        split: str = "train",
        transform: Optional[Callable] = None,
        target_size: Tuple[int, int] = (224, 224),
        image_col: str = "image_path",
        resize_mode: str = "stretch",
        use_clahe: bool = False,
    ):
        assert split in ("train", "val", "test"), f"Unknown split: {split}"
        assert resize_mode in ("stretch", "pad"), f"Unknown resize_mode: {resize_mode}"
        self.resize_mode = resize_mode
        self.use_clahe = use_clahe
        self.split = split
        self.target_size = target_size
        self.data_root = Path(data_root)
        self.image_col = image_col

        # patient_splits.csv decides which patients belong to this split
        split_df = pd.read_csv(split_file)
        patient_ids = set(split_df.loc[split_df["split"] == split, "patient_id"])

        # full_annotated.csv (same folder) holds image paths and labels
        full = pd.read_csv(Path(split_file).parent / "full_annotated.csv")
        self.df = full[full["patient_id"].isin(patient_ids)].reset_index(drop=True)

        self.transform = transform or self._default_transforms()
        print(f"[{split}] {len(self.df)} images from {len(patient_ids)} patients "
              f"({self.df['label'].mean():.1%} malignant)")

    def _resize_steps(self):
        """'stretch': squash to a square. 'pad': keep aspect ratio, pad with black to a square."""
        h, w = self.target_size
        if self.resize_mode == "pad":
            return [A.LongestMaxSize(max_size=max(h, w)),
                    A.PadIfNeeded(min_height=h, min_width=w, border_mode=cv2.BORDER_CONSTANT, fill=0)]
        return [A.Resize(h, w)]

    def _pre_steps(self):
        steps = []
        if self.use_clahe:
            steps.append(A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0))
        return steps

    def _default_transforms(self):
        if self.split == "train":
            return A.Compose([
                *self._pre_steps(),
                *self._resize_steps(),
                A.HorizontalFlip(p=0.5),
                A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05),
                         rotate=(-15, 15), border_mode=cv2.BORDER_REFLECT_101, p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
                A.GaussNoise(std_range=(0.02, 0.08), p=0.2),
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ToTensorV2(),
            ])
        # validation / test: no random augmentation
        return A.Compose([
            *self._pre_steps(),
            *self._resize_steps(),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])

    def _load_image(self, rel_path: str) -> np.ndarray:
        full_path = self.data_root / rel_path
        img = cv2.imread(str(full_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {full_path}")
        return np.stack([img] * 3, axis=-1)   # pretrained models expect 3 channels

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        rel_path = row[self.image_col]
        image = self._load_image(rel_path)
        image = self.transform(image=image)["image"]
        label = torch.tensor(int(row["label"]), dtype=torch.long)
        return image, label, rel_path


def _seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_dataloaders(
    split_file=DEFAULT_SPLIT_FILE,
    data_root=DEFAULT_DATA_ROOT,
    batch_size: int = 32,
    num_workers: int = 0,
    target_size: Tuple[int, int] = (224, 224),
    resize_mode: str = "stretch",
    use_clahe: bool = False,
    seed: Optional[int] = None,
):
    """Create train / val / test dataloaders."""
    pin = torch.cuda.is_available()
    ds_kw = dict(target_size=target_size, resize_mode=resize_mode, use_clahe=use_clahe)
    train_ds = CBISDDSMDataset(split_file, data_root, "train", **ds_kw)
    val_ds = CBISDDSMDataset(split_file, data_root, "val", **ds_kw)
    test_ds = CBISDDSMDataset(split_file, data_root, "test", **ds_kw)

    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin)
    train_kw = dict(kw)
    if seed is not None:
        g = torch.Generator()
        g.manual_seed(seed)
        train_kw["generator"] = g
        if num_workers > 0:
            train_kw["worker_init_fn"] = _seed_worker
    return (
        DataLoader(train_ds, shuffle=True, **train_kw),
        DataLoader(val_ds, shuffle=False, **kw),
        DataLoader(test_ds, shuffle=False, **kw),
    )


if __name__ == "__main__":
    # Smoke test: load one batch, print its shape, and save a picture to check by eye.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train_loader, val_loader, test_loader = get_dataloaders(batch_size=8, num_workers=0)
    print(f"\nBatches -> train: {len(train_loader)}, val: {len(val_loader)}, test: {len(test_loader)}")

    images, labels, paths = next(iter(train_loader))
    print(f"Batch shape: {tuple(images.shape)}   (expected: (8, 3, 224, 224))")
    print(f"Labels: {labels.tolist()}")
    print(f"Pixel range after normalization: {images.min():.2f} to {images.max():.2f}")

    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    shown = (images * std + mean).clamp(0, 1)

    out = ROOT / "outputs" / "figures" / "sample_batch.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    for ax, img, lab in zip(axes.ravel(), shown, labels):
        ax.imshow(img.permute(1, 2, 0).numpy())
        ax.set_title("malignant" if lab.item() == 1 else "benign")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    print(f"\nSaved a picture of this batch to: {out}")
