# Breast Lesion Classification from Mammogram Crops (CBIS-DDSM)

A PyTorch pipeline that classifies cropped mammogram lesion images as **benign or malignant**, using the CBIS-DDSM dataset. It uses patient-level data splits to prevent leakage, compares a from-scratch CNN with ImageNet-pretrained models, and evaluates with clinically oriented metrics (ROC-AUC, sensitivity and specificity at validation-chosen thresholds, patient-level confidence intervals) and Grad-CAM heatmaps.

> **Status: research prototype. Not for clinical use.**  
> **Live Demo:** [breast-cancer-detection-cbis-ddsm-lesion-review.streamlit.app](https://breast-cancer-detection-cbis-ddsm-lesion-review.streamlit.app/) (Upload Crop & Operating Thresholds tabs work immediately using the `v1.0.0` release weights)

## Preview

### Interactive Web App (`app.py`)
An editorial Streamlit interface for inspecting cropped mammogram lesions, adjusting validation-chosen thresholds, and viewing averaged Grad-CAM overlays across the 3-seed EfficientNet-B0 ensemble.

![Streamlit App Screenshot](docs/assets/app_screenshot.png)

### Grad-CAM Explainability Grid (held-out test set)
Three randomly selected test images per outcome group (true positive, true negative, false negative, false positive) from the first EfficientNet-B0 model.

![Grad-CAM Grid](docs/assets/gradcam_grid.png)

## Summary of results

Final model: an **ensemble of three EfficientNet-B0 networks** (same settings, different random seeds) that averages their predictions, each also averaged with a horizontally flipped copy of the image. It was chosen on validation data.

- Test ROC-AUC **0.79** (95% CI 0.74–0.84, resampling patients) on 236 held-out patients. A typical single EfficientNet-B0 scores **0.776 ± 0.006** (mean ± SD over 3 seeds); the ensemble adds about 0.015 AUC.
- At the default 0.5 threshold the ensemble has low sensitivity (0.52) and high specificity (0.85).
- With a threshold chosen on the validation set to reach 85% sensitivity, test sensitivity was **0.84** (0.78–0.89) at specificity **0.58** (0.50–0.65).
- Pretraining matters: a from-scratch CNN reached only 0.58 test AUC (an untuned reference).
- Keeping each crop's aspect ratio by padding instead of stretching did **not** improve validation AUC.
- Run-to-run variation is about ±0.02 AUC even with fixed seeds, so small differences between single runs should not be over-interpreted.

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
- **Batch size:** 32. **Input size:** 224 × 224. By default non-square crops are stretched to a square; `--resize_mode pad` keeps the aspect ratio and pads with black.
- **Normalization:** fixed ImageNet mean and standard deviation.
- **Augmentation (training only):** horizontal flip, small affine transform (scale 0.9–1.1, translation ±5%, rotation ±15°), brightness/contrast, Gaussian noise. Validation and test use resize and normalize only.
- **Model selection and early stopping:** best epoch by validation AUC. Early-stopping patience: 15 for the first SimpleCNN and EfficientNet-B0 runs, 6 for the two ResNet50 runs, 8 for the multi-seed EfficientNet-B0 runs (at most 25 epochs).
- **Seeds:** `train.py --seed` fixes weight initialization, data order and augmentation. GPU training is still not bit-exact: repeating a run with the same seed changed validation AUC by about 0.02. The first runs of each model were not seeded.
- **Hardware:** SimpleCNN trained on CPU; the pretrained models trained on a Kaggle Tesla T4 GPU.

## Results

### Model comparison (test set, 527 images from 236 patients)

Sensitivity and specificity are at the default 0.5 threshold. For single runs, confidence intervals resample images (1,000 bootstrap draws); for the ensemble they resample patients.

| Model | Val AUC | Test AUC (95% CI) | Sensitivity | Specificity |
|---|---|---|---|---|
| SimpleCNN (from scratch), 1 run | 0.655 | 0.579 (0.528–0.630) | 0.680 | 0.437 |
| ResNet50, frozen, 1 run | 0.722 | 0.687 (0.643–0.730) | 0.513 | 0.744 |
| ResNet50, fine-tuned, 1 run | 0.769 | 0.768 (0.727–0.807) | 0.568 | 0.826 |
| EfficientNet-B0, first run (unseeded) | 0.821 | 0.794 (0.752–0.829) | 0.530 | 0.874 |
| EfficientNet-B0, 3 seeds, mean ± SD | 0.800 ± 0.007 | 0.776 ± 0.006 | not computed | not computed |
| **EfficientNet-B0 ensemble (3 seeds) + flip** | **0.814** | **0.792 (0.740–0.838)** | 0.517 | 0.846 |

Notes on reading this table:

- Compare models by AUC. Sensitivity and specificity at 0.5 depend on where each model's probabilities happen to fall.
- The first EfficientNet-B0 run (0.794) was likely on the lucky side of run-to-run variation: three later seeded runs scored 0.770–0.782 on test. Report 0.776 ± 0.006 as the typical single-model value.
- Pretrained models clearly beat the from-scratch baseline. Differences among the pretrained models are within about 0.02–0.03 AUC and should not be over-interpreted; ResNet50 and the ranking of the single runs come from one training run each.
- The SimpleCNN was an **untuned reference**. Its best checkpoint came at epoch 1, so part of its gap to the pretrained models reflects an under-tuned baseline and not only the value of pretraining.

### Resize experiment: stretch vs pad (EfficientNet-B0, 3 seeds each)

| Resize mode | Val AUC (mean ± SD) | Test AUC (mean ± SD) |
|---|---|---|
| Stretch to 224 × 224 | 0.800 ± 0.007 | 0.776 ± 0.006 |
| Pad to square (keep aspect ratio) | 0.803 ± 0.010 | 0.749 ± 0.020 |

Validation AUC is effectively tied, so the simpler stretch option was kept. Test AUC was lower with padding, but the mode was chosen on validation data and only three seeds were run per mode.

### Threshold analysis (ensemble)

At the default 0.5 threshold the model misses many malignant cases. Thresholds below were **chosen on the validation set only** and applied unchanged to the test set. Confidence intervals resample whole **patients**. Patient-level test ROC-AUC: 0.792 (0.740–0.838); validation AUC: 0.814.

| Operating point | Threshold | Val sensitivity | Test sensitivity (95% CI) | Test specificity (95% CI) | PPV | NPV |
|---|---|---|---|---|---|---|
| Default | 0.500 | 0.574 | 0.517 (0.43–0.59) | 0.846 (0.79–0.89) | 0.729 | 0.687 |
| Youden (validation) | 0.375 | 0.775 | 0.684 (0.61–0.76) | 0.754 (0.69–0.81) | 0.690 | 0.749 |
| Sensitivity ≥ 85% (validation) | 0.269 | 0.853 | 0.838 (0.78–0.89) | 0.580 (0.50–0.65) | 0.614 | 0.817 |
| Sensitivity ≥ 90% (validation) | 0.189 | 0.902 | 0.923 (0.88–0.96) | 0.430 (0.36–0.50) | 0.564 | 0.875 |

Raising sensitivity costs specificity: catching about 85% of malignant cases means flagging about 42% of benign ones, and catching about 92% means flagging about 57%. Which trade-off is appropriate is a clinical judgment, so the whole table is reported. **PPV and NPV apply only to this dataset**, where 44% of test cases are malignant; real screening populations have far lower prevalence and would give much lower PPV.

### Explainability (Grad-CAM)

Grad-CAM heatmaps (the first EfficientNet-B0 model, last convolutional feature map, malignant class) were generated for 12 randomly selected test images, three from each outcome group (true positive, true negative, false negative, false positive); see `outputs/figures/gradcam/gradcam_grid.png`. They were not repeated for the ensemble.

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
│   │   └── dataset.py             # PyTorch Dataset / DataLoaders (stretch or pad)
│   ├── models/baseline_cnn.py     # SimpleCNN + TransferLearningModel (timm backbones)
│   ├── training/train.py          # Training loop, seeds, early stopping, TensorBoard
│   ├── evaluation/
│   │   ├── evaluate.py            # Metrics, bootstrap CIs, ROC / PR / calibration plots
│   │   ├── threshold_analysis.py  # Validation-chosen thresholds, patient-level CIs
│   │   ├── ensemble_predict.py    # Average several checkpoints (with flip averaging)
│   │   ├── threshold_from_probs.py# Threshold table from saved ensemble predictions
│   │   └── list_runs.py           # Summarize all training runs
│   └── visualization/gradcam.py   # Grad-CAM grid + border statistic
├── outputs/                   # Not tracked: models/, figures/, ensemble/
├── requirements.txt
├── setup_env.py               # Create folders, download the dataset
└── README.md
```

## Setup

**Requirements:** Python 3.10 or newer. This project uses **PyTorch** (not TensorFlow). It was developed on Python 3.14 (local, CPU) and run on Python 3.13 (Kaggle GPU). A CUDA GPU is optional but strongly recommended for the pretrained models.

Commands below are for Windows PowerShell and use the `py` launcher; on Linux/macOS use `python`.

```powershell
git clone <your-repo-url>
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
# 1. Data: extract, link, split, verify (expect 10237 JPEGs, 0 mask-like images)
py src/data/extract_missing.py
py src/data/build_image_index.py
py src/data/create_splits.py        # run once; reuse the files afterwards
py src/data/check_images.py
py src/data/dataset.py              # smoke test; look at outputs/figures/sample_batch.png

# 2. Train (examples). Use --seed for repeatable runs; add --resize_mode pad to keep aspect ratio
py src/training/train.py --model_type simple --epochs 30 --batch_size 32 --lr 1e-3
py src/training/train.py --model_type transfer --backbone efficientnet_b0 --seed 1 --epochs 25 --patience 8 --batch_size 32 --lr 1e-4
py src/training/train.py --model_type transfer --backbone resnet50 --epochs 30 --patience 6 --lr 1e-4
py src/training/train.py --model_type transfer --backbone resnet50 --freeze_backbone --epochs 30 --patience 6 --lr 1e-3

# 3. Inspect and evaluate a single model
py src/evaluation/list_runs.py
py src/evaluation/evaluate.py --model_path outputs/models/<run_name>/best_model.pt --output_dir outputs/figures/evaluation_<name>
py src/evaluation/threshold_analysis.py --model_path outputs/models/<run_name>/best_model.pt
py src/visualization/gradcam.py --model_path outputs/models/<run_name>/best_model.pt

# 4. Ensemble of several checkpoints, then its threshold table
py src/evaluation/ensemble_predict.py --ckpt_glob "outputs/models/*/best_model.pt"
py src/evaluation/threshold_from_probs.py --probs outputs/ensemble/ensemble_probs.npz
```

Each training run creates its own folder `outputs/models/<model>_<backbone>_<resize>_s<seed>_<timestamp>/` containing `best_model.pt`, `config.json`, TensorBoard logs and `results.json`. Monitor with `tensorboard --logdir outputs/models`. `evaluate.py`, `threshold_analysis.py` and `gradcam.py` read the resize mode from each model's saved config, so a model is always evaluated the way it was trained.

On a CPU, the small CNN takes about a minute per epoch; the pretrained models are impractically slow for training without a GPU, but predicting with them (evaluation, ensembling) takes only minutes.

## Interactive Web App

Run the Streamlit app from the project root:

```powershell
py -m streamlit run app.py
```

On first launch on a fresh clone (or Streamlit Community Cloud), `app.py` automatically downloads the 3 slimmed EfficientNet-B0 checkpoints and saved ensemble evaluation files (~54 MB total) from the [v1.0.0 GitHub Release](https://github.com/mujahidmariyam7089-prog/Breast-Cancer-Detection/releases/tag/v1.0.0) and verifies their SHA-256 checksums.

- **Upload Mammogram Crop** and **Threshold & ROC Explorer** work immediately with just the downloaded release assets.
- **Test Set Explorer** additionally requires the CBIS-DDSM image folder (`data/cbis-ddsm/`).

### Deploy on Streamlit Community Cloud (free)

1. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, and click **New app**.
2. Select repository **`mujahidmariyam7089-prog/Breast-Cancer-Detection`**, branch **`main`**, main file path **`app.py`**.
3. Click **Deploy** (`packages.txt` installs `libgl1` and `libglib2.0-0` for OpenCV/Grad-CAM on Linux, and `app.py` auto-downloads the ~54 MB `v1.0.0` weights on first boot).
4. Once live, paste the `https://*.streamlit.app` URL into your GitHub **About → Website** field and CV.

> Research prototype only — analyzes cropped mammogram X-ray images, not for clinical use.

### Training on a free Kaggle GPU

1. Zip `src/` and `splits/` with **forward-slash paths** (PowerShell's `Compress-Archive` writes backslashes, which Kaggle rejects):
   ```powershell
   py -c "import zipfile, pathlib; z = zipfile.ZipFile('cbis_code.zip', 'w', zipfile.ZIP_DEFLATED); [z.write(p, p.as_posix()) for d in ('src', 'splits') for p in pathlib.Path(d).rglob('*') if p.is_file() and '__pycache__' not in p.parts]; z.close()"
   ```
2. Upload it as a private Kaggle dataset (use "New Version" and choose replace to update it). Create a notebook, attach **both** your code dataset and the public CBIS-DDSM dataset, and enable a GPU accelerator and Internet (needed to download pretrained weights). Verify the images are attached before training, for example by counting that the files listed in `splits/full_annotated.csv` exist.
3. In the notebook, point the scripts at Kaggle's folders and write outputs to `/kaggle/working`:
   ```python
   !python <code>/src/training/train.py --model_type transfer --backbone efficientnet_b0 --seed 1 --epochs 25 --patience 8 --lr 1e-4 --split_file <code>/splits/patient_splits.csv --data_root <images> --output_dir /kaggle/working/outputs/exp_s1 --num_workers 2
   ```
   Inside a Python `for` loop, `!` commands do not substitute `{variables}`; call the script with `subprocess` instead.
4. Download the results before the session ends; Kaggle deletes `/kaggle/working` afterwards. Large zips may fail in the browser, so download only what you need (for example the best checkpoints or the saved predictions).

## Limitations

- **Cropped lesions, not screening.** Each input is a crop around an already-located lesion, so this is a lesion-classification task, not a whole-mammogram screening system.
- **Single dataset, no external validation.** All results are from CBIS-DDSM and may not transfer to other scanners, populations or sites.
- **Small test set.** 236 test patients; confidence intervals are wide enough that gaps below about 0.03 AUC should not be over-interpreted. Intervals in the single-model comparison table resample images, which understates uncertainty because patients contribute several images.
- **Limited repeats.** Only EfficientNet-B0 was trained with multiple seeds (3 per setting). The other models were trained once, and even with a fixed seed, GPU runs vary by about ±0.02 AUC. Hyperparameter tuning was limited, and the from-scratch baseline in particular was not tuned.
- **High disease prevalence.** About 41% of images are malignant (44% in the test set) because CBIS-DDSM contains cases referred for follow-up. PPV and NPV would be very different in a screening population.
- **Label definition.** `BENIGN_WITHOUT_CALLBACK` is treated as benign; labels come from pathology on the annotated abnormality.
- **Resolution.** Crops are resized to 224 × 224, which loses fine calcification detail on large crops. Higher resolutions were not tested.
- **Threshold choice.** Thresholds were selected on a validation set of 234 patients; the achieved test sensitivity matched the 85% target closely and overshot the 90% target, but intervals remain wide.
- **Explainability is qualitative.** Grad-CAM was reviewed on a small random sample from the first single model and not compared against lesion masks.
- **No clinical metadata** (age, density, history) is used.

## Ethics and privacy

- Only the public, de-identified CBIS-DDSM dataset (TCIA / NCI) is used; no patient-identifiable information.
- No clinical claims are made. The model has not been validated for diagnostic use and must not be used for patient care.

## Acknowledgements

- **Dataset:** Lee et al., "A curated mammography data set for use in computer-aided detection and diagnosis research", *Scientific Data* (2017), via The Cancer Imaging Archive.
- **Kaggle mirror:** `awsaf49/cbis-ddsm-breast-cancer-image-dataset`.
- **Libraries:** PyTorch, timm (pretrained backbones), albumentations, scikit-learn, pytorch-grad-cam.

## License

- [MIT License](LICENSE).
- **Dataset:** CBIS-DDSM follows its own license (TCIA / NCI).
- **Pretrained weights:** follow the licenses of their respective sources (via timm).

