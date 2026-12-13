"""
CBIS-DDSM Dataset class for PyTorch.
Handles patient-level splits, image loading, and transforms.
"""
import os
from pathlib import Path
from typing import Tuple, Optional, Callable

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import cv2
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2


class CBISDDSMDataset(Dataset):
    """PyTorch Dataset for CBIS-DDSM mammograms."""

    def __init__(
        self,
        split_file: str,
        data_root: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        target_size: Tuple[int, int] = (224, 224),
        pathology_mapping: Optional[dict] = None,
    ):
        """
        Args:
            split_file: Path to patient_splits.csv (patient_id, split)
            data_root: Root directory containing images (jpeg or dicom folders)
            split: One of 'train', 'val', 'test'
            transform: Albumentations transform pipeline
            target_size: (H, W) for resizing
            pathology_mapping: Dict mapping pathology strings to class indices
        """
        self.split = split
        self.target_size = target_size
        self.data_root = Path(data_root)

        # Default pathology mapping (binary: benign=0, malignant=1)
        self.pathology_mapping = pathology_mapping or {
            "BENIGN": 0,
            "BENIGN_WITHOUT_CALLBACK": 0,
            "MALIGNANT": 1,
        }

        # Load split file
        split_df = pd.read_csv(split_file)
        patient_col = [c for c in split_df.columns if 'patient' in c.lower()][0]
        self.patient_ids = split_df[split_df['split'] == split][patient_col].unique()

        # Load full annotated data to get image paths and labels
        full_file = Path(split_file).parent / "full_annotated.csv"
        if full_file.exists():
            self.full_df = pd.read_csv(full_file)
        else:
            # Fallback: try to find CSV files
            csv_dir = Path(data_root).parent / "csv"
            self.full_df = self._load_and_combine_csvs(csv_dir)

        # Filter to this split's patients
        patient_col = [c for c in self.full_df.columns if 'patient' in c.lower()][0]
        self.df = self.full_df[self.full_df[patient_col].isin(self.patient_ids)].copy().reset_index(drop=True)

        print(f"[{split}] Dataset: {len(self.df)} samples from {len(self.patient_ids)} patients")

        # Setup transforms
        self.transform = transform or self._default_transforms()

    def _load_and_combine_csvs(self, csv_dir):
        """Fallback: load CSVs directly."""
        files = [
            'mass_case_description_train_set.csv',
            'mass_case_description_test_set.csv',
            'calc_case_description_train_set.csv',
            'calc_case_description_test_set.csv',
        ]
        dfs = []
        for f in files:
            fpath = csv_dir / f
            if fpath.exists():
                df = pd.read_csv(fpath)
                df['abnormality_type'] = 'mass' if 'mass' in f else 'calcification'
                dfs.append(df)
        return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

    def _default_transforms(self):
        """Default transforms for train/val/test."""
        if self.split == "train":
            return A.Compose([
                A.Resize(self.target_size[0], self.target_size[1]),
                A.HorizontalFlip(p=0.5),
                A.RandomRotate90(p=0.3),
                A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
                A.GaussNoise(var_limit=(10, 50), p=0.2),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])
        else:
            return A.Compose([
                A.Resize(self.target_size[0], self.target_size[1]),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])

    def _load_image(self, img_path: str) -> np.ndarray:
        """Load image from various formats (jpeg, png, dicom)."""
        full_path = self.data_root / img_path

        # Try different extensions if file not found
        if not full_path.exists():
            for ext in ['.jpg', '.jpeg', '.png', '.dcm', '.dicom']:
                alt_path = full_path.with_suffix(ext)
                if alt_path.exists():
                    full_path = alt_path
                    break

        if not full_path.exists():
            # Try searching in jpeg/ and dicom/ subdirs
            for subdir in ['jpeg', 'dicom', 'images']:
                alt_path = self.data_root / subdir / img_path
                if alt_path.exists():
                    full_path = alt_path
                    break
                for ext in ['.jpg', '.jpeg', '.png', '.dcm']:
                    alt_path2 = alt_path.with_suffix(ext)
                    if alt_path2.exists():
                        full_path = alt_path2
                        break

        if not full_path.exists():
            raise FileNotFoundError(f"Image not found: {img_path} (searched in {self.data_root})")

        # Load based on extension
        suffix = full_path.suffix.lower()
        if suffix in ['.dcm', '.dicom']:
            import pydicom
            dcm = pydicom.dcmread(str(full_path))
            img = dcm.pixel_array.astype(np.float32)
            # Normalize DICOM to 0-255
            if img.max() > 255:
                img = (img / img.max() * 255).astype(np.uint8)
        else:
            img = cv2.imread(str(full_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                img = np.array(Image.open(full_path).convert('L'))

        # Ensure 3-channel for pretrained models
        if len(img.shape) == 2:
            img = np.stack([img] * 3, axis=-1)
        elif img.shape[2] == 4:
            img = img[:, :, :3]

        return img

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Find image path column
        path_cols = [c for c in self.df.columns if any(k in c.lower() for k in ['path', 'image', 'file', 'dcm', 'jpg'])]
        if not path_cols:
            raise ValueError("No image path column found in dataframe")
        img_path = row[path_cols[0]]

        # Load image
        image = self._load_image(img_path)

        # Apply transforms
        augmented = self.transform(image=image)
        image_tensor = augmented['image']

        # Get label
        if 'pathology' in row:
            label_str = str(row['pathology']).upper().strip()
            label = self.pathology_mapping.get(label_str, 0)
        else:
            label = 0  # Default

        return image_tensor, torch.tensor(label, dtype=torch.long), img_path


def get_dataloaders(
    split_file: str,
    data_root: str,
    batch_size: int = 32,
    num_workers: int = 4,
    target_size: Tuple[int, int] = (224, 224),
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train/val/test dataloaders."""
    train_ds = CBISDDSMDataset(split_file, data_root, split="train", target_size=target_size)
    val_ds = CBISDDSMDataset(split_file, data_root, split="val", target_size=target_size)
    test_ds = CBISDDSMDataset(split_file, data_root, split="test", target_size=target_size)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Quick test
    split_file = "../splits/patient_splits.csv"
    data_root = "../data/cbis-ddsm"

    if Path(split_file).exists():
        train_loader, val_loader, test_loader = get_dataloaders(split_file, data_root, batch_size=4)
        print(f"\nTrain batches: {len(train_loader)}")
        print(f"Val batches: {len(val_loader)}")
        print(f"Test batches: {len(test_loader)}")

        # Test one batch
        for images, labels, paths in train_loader:
            print(f"Batch shape: {images.shape}, Labels: {labels}")
            break
    else:
        print("Run create_splits.py first!")