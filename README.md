# Breast Cancer Detection from Mammograms (CBIS-DDSM)

## Overview
This project builds a deep learning pipeline to classify mammograms as benign or malignant using the CBIS-DDSM dataset. We implement patient-level data splits to prevent leakage, train CNN models (from scratch and transfer learning), and evaluate with clinical metrics including sensitivity, specificity, and ROC-AUC.

## Status
🔬 Research prototype. Not for clinical use.

## Dataset
- **Source**: CBIS-DDSM (Curated Breast Imaging Subset of DDSM) via Kaggle mirror
- **Patients**: ~1,500+ patients across train/test splits
- **Classes**: Binary (Benign vs Malignant) — includes masses and calcifications
- **Images**: Full mammograms and ROI crops in DICOM/JPEG format
- **Preprocessing**: Patient-level splits, resizing to 224×224, ImageNet normalization

## Repository Structure
```
.
├── configs/              # Experiment configurations
├── data/
│   └── cbis-ddsm/        # Dataset (downloaded from Kaggle)
│       ├── csv/          # Original CSV files
│       ├── jpeg/         # JPEG images
│       └── dicom/        # Original DICOM files
├── notebooks/
│   └── 01_explore_data.ipynb  # Data exploration
├── outputs/
│   ├── models/           # Trained model checkpoints
│   ├── logs/             # TensorBoard logs
│   └── figures/          # Generated plots
├── splits/
│   ├── patient_splits.csv      # Patient-level splits (USE THIS)
│   ├── full_annotated.csv      # Full data with split labels
│   └── split_info.json         # Split metadata
├── src/
│   ├── data/
│   │   ├── create_splits.py    # Patient-level split creation (CRITICAL)
│   │   └── dataset.py          # PyTorch Dataset/DataLoader
│   ├── models/
│   │   └── baseline_cnn.py     # SimpleCNN + TransferLearningModel
│   ├── training/
│   │   └── train.py            # Training loop with early stopping
│   ├── evaluation/
│   │   └── evaluate.py         # Comprehensive evaluation
│   └── visualization/
│       └── gradcam.py          # Grad-CAM visualizations
├── requirements.txt
├── setup_env.py
└── README.md
```

## Setup

### Prerequisites
- Python 3.10+
- CUDA-capable GPU (recommended) or CPU
- Kaggle account with API token

### Installation
```bash
# Clone and enter project
git clone <your-repo>
cd cbis-ddsm-breast-cancer

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up Kaggle credentials
# 1. Go to https://www.kaggle.com/settings
# 2. Create New API Token → downloads kaggle.json
# 3. Place at ~/.kaggle/kaggle.json (Linux/Mac) or C:\Users\<you>\.kaggle\kaggle.json (Windows)

# Run setup (downloads dataset, creates project structure)
python setup_env.py
```

## Usage

### 1. Explore Data
```bash
jupyter notebook notebooks/01_explore_data.ipynb
```

### 2. Create Patient-Level Splits (Run Once!)
```bash
python src/data/create_splits.py
```
This creates `splits/patient_splits.csv` — **use this for ALL experiments** to prevent data leakage.

### 3. Train Models

**Baseline CNN (from scratch):**
```bash
python src/training/train.py \
  --model_type simple \
  --epochs 30 \
  --batch_size 32 \
  --lr 1e-3
```

**Transfer Learning (ResNet50):**
```bash
python src/training/train.py \
  --model_type transfer \
  --backbone resnet50 \
  --epochs 50 \
  --batch_size 32 \
  --lr 1e-4 \
  --freeze_backbone
```

**Transfer Learning (EfficientNet-B0):**
```bash
python src/training/train.py \
  --model_type transfer \
  --backbone efficientnet_b0 \
  --epochs 50 \
  --batch_size 32 \
  --lr 1e-4
```

### 4. Monitor Training
```bash
tensorboard --logdir outputs/models
```

### 5. Evaluate Best Model
```bash
python src/evaluation/evaluate.py \
  --model_path outputs/models/<run_name>/best_model.pt \
  --split_file splits/patient_splits.csv \
  --data_root data/cbis-ddsm
```

### 6. Generate Grad-CAM Visualizations
```bash
python src/visualization/gradcam.py \
  --model_path outputs/models/<run_name>/best_model.pt \
  --split_file splits/patient_splits.csv \
  --data_root data/cbis-ddsm \
  --output_dir outputs/figures/gradcam
```

## Method

### Model Architectures
| Model | Backbone | Parameters | Pretrained |
|-------|----------|------------|------------|
| SimpleCNN | Custom 4-block CNN | ~2.1M | No |
| Transfer-ResNet50 | ResNet50 (ImageNet) | ~23.5M | Yes |
| Transfer-EfficientNet-B0 | EfficientNet-B0 | ~4.0M | Yes |

### Training Details
- **Loss**: CrossEntropy with label smoothing (0.1)
- **Optimizer**: AdamW (lr=1e-4, weight_decay=1e-4)
- **Scheduler**: CosineAnnealingWarmRestarts (T₀=10)
- **Augmentation** (train only): HorizontalFlip, RandomRotate90, ShiftScaleRotate, BrightnessContrast, GaussNoise
- **Normalization**: ImageNet mean/std (fit on training set only)
- **Early Stopping**: Patience=15 on validation AUC
- **Batch Size**: 32
- **Image Size**: 224×224

### Data Leakage Prevention
**Critical**: The official CBIS-DDSM train/test split is **not patient-disjoint** — 31 patients appear in both splits when combining mass and calcification cohorts.

Our solution:
1. Combine all 4 CSVs into one dataframe
2. Extract patient_id for every image
3. Split by patient using `GroupShuffleSplit` (70/15/15 train/val/test)
4. Save split as `splits/patient_splits.csv` — reuse for every experiment
5. Augmentation applied only after splitting, only on training set
6. Normalization statistics fit on training set only
7. Test set touched **once** at final evaluation

Verification: `assert len(set(train_patients) & set(val_patients) & set(test_patients)) == 0`

## Results

| Model | Val AUC | Test AUC | Test Sensitivity | Test Specificity | Test Balanced Acc |
|-------|---------|----------|------------------|------------------|-------------------|
| SimpleCNN | — | — | — | — | — |
| ResNet50 (frozen) | — | — | — | — | — |
| ResNet50 (fine-tuned) | — | — | — | — | — |
| EfficientNet-B0 | — | — | — | — | — |

*Fill in after training. Include 95% confidence intervals via bootstrapping.*

## Data Leakage Prevention
See [Method → Data Leakage Prevention](#data-leakage-prevention) and `src/data/create_splits.py`.

Key checks performed automatically:
- Patient ID intersection between splits is empty
- Split distribution by abnormality type (mass/calcification)
- Split distribution by pathology (benign/malignant)

## Limitations
- Single dataset (CBIS-DDSM only) — no external validation
- Retrospective data — spectrum bias possible
- Class imbalance (more benign than malignant)
- No clinical metadata integration (age, family history, etc.)
- ROI-level labels vs image-level prediction mismatch
- 224×224 resolution may lose fine calcifications

## Ethics and Privacy
- Public de-identified dataset only (TCIA/CBIS-DDSM)
- No patient-identifiable information used
- No clinical claims — research prototype only
- Model not validated for diagnostic use

## Acknowledgements
- **Dataset**: CBIS-DDSM (Lee et al., 2017) via The Cancer Imaging Archive
- **Kaggle Mirror**: awsaf49/cbis-ddsm-breast-cancer-image-dataset
- **Papers**: 
  - Lee et al., "Curated Breast Imaging Subset of DDSM" (2017)
  - Recent mammography DL surveys for methodology reference

## License
- **Code**: MIT License
- **Dataset**: CBIS-DDSM follows its own license (TCIA/NCI)
- **Pretrained weights**: Respective model licenses (PyTorch/timm)