# Breast Lesion Classification from Mammogram Crops (CBIS-DDSM)

A PyTorch pipeline that classifies cropped mammogram lesion images as **benign or malignant**, using the CBIS-DDSM dataset. It uses patient-level data splits to prevent leakage, compares a from-scratch CNN with ImageNet-pretrained models, and evaluates with clinically oriented metrics (ROC-AUC, sensitivity, specificity, calibration-free threshold analysis, Grad-CAM).

> **Status: research prototype. Not for clinical use.**

## Summary of results

Best model: **EfficientNet-B0 (ImageNet-pretrained, fully fine-tuned)**, chosen on validation AUC.

- Test ROC-AUC **0.79** (95% CI 0.75–0.83, resampling patients) on 236 held-out patients.
- At the default 0.5 threshold, sensitivity is only 0.53 (specificity 0.87).
- With a threshold chosen on the validation set to reach 85% sensitivity, test sensitivity was **0.84** (0.79–0.89) at specificity **0.56** (0.49–0.61).
- Pretraining matters: a from-scratch CNN reached only 0.58 test AUC (but see the caveat about that baseline below).

## Dataset

- **Source:** CBIS-DDSM (Curated Breast Imaging Subset of DDSM), Kaggle mirror `awsaf49/cbis-ddsm-breast-cancer-image-dataset` (JPEG conversion, plus the original case CSVs).
- **Rows:** 3,568 annotated abnormalities (masses and calcifications; official train and test CSVs combined) from **1,566 patients**. One row has no cropped image, leaving **3,567 images** used here.
- **Labels (binary):** malignant = 1 (1,457 rows); benign = 0 (2,111 rows: `BENIGN` 1,429 + `BENIGN_WITHOUT_CALLBACK` 682).
- **Input images:** the **cropped lesion image** for each abnormality (median about 337 × 340 pixels, up to about 3,800 pixels on a side), resized to 224 × 224 and replicated to 3 channels.

### Data findings worth knowing

1. **The official train/test split is not patient-disjoint.** 31 patients appear in both official splits. This project ignores the official split and re-splits by patient.
2. **Cropped images and ROI masks share a folder.** In 97% of rows, the cropped image and the ROI mask are two files in the same series folder, and the file names do not say which is which. The mask has the size of the full mammogram (thousands of pixels per side) and the crop is small, so `build_image_index.py` takes the **smaller file as the crop and the larger as the mask**. Naive mapping silently feeds masks (white blobs on black) to the model. `check_images.py` verifies that no training image is mask-like (0 of 3,567).
3. The Kaggle download may extract incompletely. `extract_missing.py` extracts only the files missing from the zip (10,237 JPEGs expected).

## Patient-level splits

Patients are shuffled with a fixed seed (42) and split 70 / 15 / 15. Every patient is in exactly one split, and the script asserts that no pair of splits shares a patient.

| Split | Patients | Images | Malignant |
|---|---|---|---|
| Train | 1,096 | 2,492 | 40.9% |
| Validation | 234 | 548 | 37.2% |
| Test | 236 | 527 | 44.4% |

The split is created **once** (`splits/patient_splits.csv`) and reused for every experiment. The malignant rate differs a little between splits because of random patient assignment with small groups. The seed was not changed to improve balance. Models were selected on **validation** AUC only; the test set was used for reporting.

## Models and training

| Model | Parameters (trainable) | Notes |
|---|---|---|
| SimpleCNN | 1.2M (1.2M) | 4-block CNN trained from scratch, learning rate 1e-3 |
| ResNet50, frozen | 24.6M (1.05M) | ImageNet weights; only the new head trains, learning rate 1e-3 |
| ResNet50, fine-tuned | 24.6M (24.6M) | ImageNet weights; all layers train, learning rate 1e-4 |
| EfficientNet-B0 | 4.7M (4.7M) | ImageNet weights; all layers train, learning rate 1e-4 |

Common settings:

- **Loss:** cross-entropy with label smoothing 0.1. **Optimizer:** AdamW, weight decay 1e-4. **Scheduler:** CosineAnnealingWarmRestarts (T0 = 10, minimum learning rate 1e-6).
- **Batch size:** 32. **Input size:** 224 × 224 (non-square crops are stretched to a square).
- **Normalization:** fixed ImageNet mean and standard deviation.
- **Augmentation (training only):** horizontal flip, small affine transform (scale 0.9–1.1, translation ±5%, rotation ±15°), brightness/contrast, Gaussian noise. Validation and test use resize and normalize only.
- **Model selection and early stopping:** best epoch by validation AUC. Early-stopping patience was 15 epochs for SimpleCNN and EfficientNet-B0, and 6 for the two ResNet50 runs.
- **Hardware:** SimpleCNN trained on CPU; the pretrained models trained on a Kaggle Tesla T4 GPU.
- **Reproducibility note:** training scripts do not fix random seeds for model initialization or data order, so rerunning will give similar but not identical results. Each model was trained once.

## Results

### Model comparison (test set, 527 images from 236 patients)

Confidence intervals resample images (1,000 bootstrap draws). Sensitivity and specificity are at the default 0.5 threshold.

| Model | Best val AUC (epoch) | Test AUC (95% CI) | Sensitivity | Specificity | Balanced accuracy |
|---|---|---|---|---|---|
| SimpleCNN (from scratch) | 0.655 (1) | 0.579 (0.528–0.630) | 0.680 | 0.437 | 0.558 |
| ResNet50, frozen | 0.722 (6) | 0.687 (0.643–0.730) | 0.513 | 0.744 | 0.628 |
| ResNet50, fine-tuned | 0.769 (28) | 0.768 (0.727–0.807) | 0.568 | 0.826 | 0.697 |
| **EfficientNet-B0** | **0.821 (8)** | **0.794 (0.752–0.829)** | 0.530 | 0.874 | 0.702 |

Notes on reading this table:

- Compare models by AUC. Sensitivity and specificity at 0.5 depend on where each model's probabilities happen to fall.
- EfficientNet-B0 and fine-tuned ResNet50 have overlapping confidence intervals, so the ranking between them is suggestive, not conclusive.
- The SimpleCNN was an **untuned reference**. Its best checkpoint came at epoch 1 and validation AUC never improved afterwards, so part of its gap to the pretrained models reflects an under-tuned baseline and not only the value of pretraining.

### Threshold analysis (EfficientNet-B0)

At the default 0.5 threshold the model misses many malignant cases. Thresholds below were **chosen on the validation set only** and then applied unchanged to the test set. Confidence intervals resample whole **patients**, because one patient can contribute several images. Patient-level test ROC-AUC: 0.793 (0.746–0.833); validation AUC: 0.821.

| Operating point | Threshold | Val sensitivity | Test sensitivity (95% CI) | Test specificity (95% CI) | PPV | NPV |
|---|---|---|---|---|---|---|
| Default | 0.500 | 0.574 | 0.530 (0.45–0.60) | 0.874 (0.83–0.91) | 0.770 | 0.699 |
| Youden (validation) | 0.377 | 0.740 | 0.628 (0.55–0.70) | 0.809 (0.75–0.85) | 0.724 | 0.731 |
| Sensitivity ≥ 85% (validation) | 0.205 | 0.853 | 0.838 (0.79–0.89) | 0.556 (0.49–0.61) | 0.601 | 0.811 |
| Sensitivity ≥ 90% (validation) | 0.158 | 0.902 | 0.902 (0.87–0.93) | 0.433 (0.37–0.49) | 0.560 | 0.847 |

Raising sensitivity costs specificity: catching about 90% of malignant cases means flagging about 57% of benign ones. Which trade-off is appropriate is a clinical judgment, so the whole table is reported. **PPV and NPV apply only to this dataset**, where 44% of test cases are malignant; real screening populations have far lower prevalence and would give much lower PPV.

### Explainability (Grad-CAM)

Grad-CAM heatmaps (EfficientNet-B0, last convolutional feature map, malignant class) were generated for 12 randomly selected test images, three from each outcome group (true positive, true negative, false negative, false positive); see `outputs/figures/gradcam/gradcam_grid.png`.

- In some correctly flagged cases, the heat was concentrated on lesion-like features (for example a cluster of calcifications).
- In many cleared and missed cases, the heat lay near the crop borders.
- Across 150 random test images, a mean of **69%** of the heatmap fell in the outer 20% frame of the crop, versus about 63% expected from a uniform heatmap. Attention is spread across the crop with a mild lean toward the periphery.

Heatmaps are coarse (7 × 7 resolution) and show where the model's evidence came from, not whether its reasoning is clinically valid. They were not compared against lesion masks, so this check does not rule out reliance on non-lesion cues.

## Repository structure

```
.
├── data/                      # Not tracked in git
│   ├── cbis-ddsm/             # Kaggle download: csv/ and jpeg/
│   └── image_index.csv        # Rows linked to crop / mask / full-image paths
├── splits/
│   ├── patient_splits.csv     # patient_id, split  (USE THIS for all experiments)
│   ├── full_annotated.csv     # Full rows with split and label
│   └── split_info.json
├── notebooks/
│   └── 01_explore_data.ipynb
├── src/
│   ├── data/
│   │   ├── extract_missing.py     # Complete an interrupted unzip
│   │   ├── build_image_index.py   # Link CSV rows to image files (crop vs mask by size)
│   │   ├── create_splits.py       # Patient-level split (run once)
│   │   ├── check_images.py        # Verify no mask-like images among crops
│   │   ├── diagnose_paths.py      # Debug aid for path mapping
│   │   └── dataset.py             # PyTorch Dataset / DataLoaders
│   ├── models/baseline_cnn.py     # SimpleCNN + TransferLearningModel (timm backbones)
│   ├── training/train.py          # Training loop, early stopping, TensorBoard
│   ├── evaluation/
│   │   ├── evaluate.py            # Metrics, bootstrap CIs, ROC / PR / calibration plots
│   │   ├── threshold_analysis.py  # Validation-chosen thresholds, patient-level CIs
│   │   └── list_runs.py           # Summarize all training runs
│   └── visualization/gradcam.py   # Grad-CAM grid + border statistic
├── outputs/                   # Not tracked: models/, figures/
├── requirements.txt
├── setup_env.py               # Create folders, download the dataset
└── README.md
```

## Setup

**Requirements:** Python 3.10 or newer. This project uses **PyTorch** (not TensorFlow). It was developed on Python 3.14 (local, CPU) and run on Python 3.13 (Kaggle GPU). A CUDA GPU is optional but strongly recommended for the pretrained models.

Commands below are for Windows PowerShell and use the `py` launcher; on Linux/macOS use `python`.

```powershell
git clone <https://github.com/mujahidmariyam7089-prog/Breast-Cancer-Detection.git>
cd cbis-ddsm-breast-cancer

py -m venv venv
venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt

# Kaggle login (OAuth, recommended); never commit tokens
kaggle auth login

# Create folders and download the dataset (several GB)
py setup_env.py
```

If `setup_env.py` complains about `kaggle.json`, the Kaggle CLI may be using OAuth or an `access_token` file instead; either works if `kaggle datasets list -s cbis-ddsm` succeeds. Keep the project outside OneDrive-style synced folders, as the data is several GB.

## Reproducing the results

Run everything from the project root.

```powershell
# 1. Make sure all JPEGs are extracted (expect 10237)
py src/data/extract_missing.py

# 2. Link CSV rows to images, then verify
py src/data/build_image_index.py
py src/data/create_splits.py        # run once; reuse the files afterwards
py src/data/check_images.py         # expect 0 mask-like images
py src/data/dataset.py              # smoke test; look at outputs/figures/sample_batch.png

# 3. Train (examples)
py src/training/train.py --model_type simple --epochs 30 --batch_size 32 --lr 1e-3
py src/training/train.py --model_type transfer --backbone efficientnet_b0 --epochs 30 --batch_size 32 --lr 1e-4
py src/training/train.py --model_type transfer --backbone resnet50 --epochs 30 --patience 6 --lr 1e-4
py src/training/train.py --model_type transfer --backbone resnet50 --freeze_backbone --epochs 30 --patience 6 --lr 1e-3

# 4. Inspect runs, evaluate, analyze thresholds, explain
py src/evaluation/list_runs.py
py src/evaluation/evaluate.py --model_path outputs/models/<run_name>/best_model.pt --output_dir outputs/figures/evaluation_<name>
py src/evaluation/threshold_analysis.py --model_path outputs/models/<run_name>/best_model.pt
py src/visualization/gradcam.py --model_path outputs/models/<run_name>/best_model.pt
```

Each training run creates its own folder `outputs/models/<model>_<backbone>_<timestamp>/` containing `best_model.pt`, `config.json`, TensorBoard logs and `results.json`. Monitor with `tensorboard --logdir outputs/models`.

On a CPU, the small CNN takes about a minute per epoch; the pretrained models are impractically slow without a GPU.

### Training on a free Kaggle GPU

1. Zip `src/` and `splits/` with **forward-slash paths** (PowerShell's `Compress-Archive` writes backslashes, which Kaggle rejects):
   ```powershell
   py -c "import zipfile, pathlib; z = zipfile.ZipFile('cbis_code.zip', 'w', zipfile.ZIP_DEFLATED); [z.write(p, p.as_posix()) for d in ('src', 'splits') for p in pathlib.Path(d).rglob('*') if p.is_file() and '__pycache__' not in p.parts]; z.close()"
   ```
2. Upload it as a private Kaggle dataset. Create a notebook, attach it together with the public CBIS-DDSM dataset, and enable a GPU accelerator and Internet (needed to download pretrained weights).
3. In the notebook, point the scripts at Kaggle's folders and write outputs to `/kaggle/working`:
   ```python
   !python <code>/src/training/train.py --model_type transfer --backbone efficientnet_b0 --epochs 30 --lr 1e-4 --split_file <code>/splits/patient_splits.csv --data_root <images> --output_dir /kaggle/working/outputs/models --num_workers 2
   ```
4. Download the results before the session ends; Kaggle deletes `/kaggle/working` afterwards. Download only what you need (for example the slim best checkpoint), since very large zips may fail in the browser.

## Limitations

- **Cropped lesions, not screening.** Each input is a crop around an already-located lesion, so this is a lesion-classification task, not a whole-mammogram screening system.
- **Single dataset, no external validation.** All results are from CBIS-DDSM and may not transfer to other scanners, populations or sites.
- **Small test set.** 236 test patients; confidence intervals are wide enough that gaps below about 0.03 AUC should not be over-interpreted. The comparison table's intervals resample images, which understates uncertainty because patients contribute several images.
- **One training run per model**, with no fixed seeds and limited hyperparameter tuning; the from-scratch baseline in particular was not tuned.
- **High disease prevalence.** About 41% of images are malignant (44% in the test set) because CBIS-DDSM contains cases referred for follow-up. PPV and NPV would be very different in a screening population.
- **Label definition.** `BENIGN_WITHOUT_CALLBACK` is treated as benign; labels come from pathology on the annotated abnormality.
- **Resolution and shape.** Crops are stretched to 224 × 224, which distorts elongated crops and loses fine calcification detail on large crops.
- **Threshold choice.** Thresholds were selected on a validation set of 234 patients; the achieved test sensitivity matched the target closely here, but intervals remain wide (for example 0.79–0.89 at the 85% target).
- **Explainability is qualitative.** Grad-CAM was reviewed on a small random sample and not compared against lesion masks.
- **No clinical metadata** (age, density, history) is used.

## Ethics and privacy

- Only the public, de-identified CBIS-DDSM dataset (TCIA / NCI) is used; no patient-identifiable information.
- No clinical claims are made. The model has not been validated for diagnostic use and must not be used for patient care.

## Acknowledgements

- **Dataset:** Lee et al., "A curated mammography data set for use in computer-aided detection and diagnosis research", *Scientific Data* (2017), via The Cancer Imaging Archive.
- **Kaggle mirror:** `awsaf49/cbis-ddsm-breast-cancer-image-dataset`.
- **Libraries:** PyTorch, timm (pretrained backbones), albumentations, scikit-learn, pytorch-grad-cam.

## License

- **Code:** MIT License (add a `LICENSE` file to the repository).
- **Dataset:** CBIS-DDSM follows its own license (TCIA / NCI).
- **Pretrained weights:** follow the licenses of their respective sources (via timm).