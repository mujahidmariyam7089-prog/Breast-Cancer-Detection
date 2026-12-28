"""
Comprehensive evaluation: metrics, confusion matrix, calibration, bootstrapped CIs.
"""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    roc_auc_score, accuracy_score, balanced_accuracy_score,
    confusion_matrix, classification_report, roc_curve,
    precision_recall_curve, average_precision_score
)
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).parent.parent))

from models.baseline_cnn import get_model
from data.dataset import get_dataloaders, CBISDDSMDataset


def bootstrap_ci(y_true, y_pred, y_prob, metric_fn, n_bootstrap=1000, confidence=0.95):
    """Compute bootstrapped confidence interval for a metric."""
    np.random.seed(42)
    n = len(y_true)
    boot_scores = []

    for _ in range(n_bootstrap):
        indices = np.random.choice(n, n, replace=True)
        try:
            score = metric_fn(y_true[indices], y_pred[indices], y_prob[indices])
            boot_scores.append(score)
        except:
            pass

    if not boot_scores:
        return None, None

    alpha = (1 - confidence) / 2
    lower = np.percentile(boot_scores, 100 * alpha)
    upper = np.percentile(boot_scores, 100 * (1 - alpha))
    return lower, upper


def sensitivity(y_true, y_pred, y_prob):
    """Sensitivity (recall for positive class)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return tp / (tp + fn) if (tp + fn) > 0 else 0


def specificity(y_true, y_pred, y_prob):
    """Specificity (recall for negative class)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return tn / (tn + fp) if (tn + fp) > 0 else 0


def ppv(y_true, y_pred, y_prob):
    """Positive predictive value."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return tp / (tp + fp) if (tp + fp) > 0 else 0


def npv(y_true, y_pred, y_prob):
    """Negative predictive value."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return tn / (tn + fn) if (tn + fn) > 0 else 0


def evaluate_model(model, loader, device, threshold=0.5):
    """Run evaluation and return all metrics."""
    model.eval()
    all_probs = []
    all_preds = []
    all_labels = []
    all_paths = []

    with torch.no_grad():
        for images, labels, paths in tqdm(loader, desc="Evaluating"):
            images = images.to(device)
            outputs = model(images)
            probs = F.softmax(outputs, dim=1)[:, 1].cpu().numpy()
            preds = (probs >= threshold).astype(int)

            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
            all_paths.extend(paths)

    all_probs = np.array(all_probs)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Core metrics
    metrics = {
        'accuracy': accuracy_score(all_labels, all_preds),
        'balanced_accuracy': balanced_accuracy_score(all_labels, all_preds),
        'roc_auc': roc_auc_score(all_labels, all_probs),
        'avg_precision': average_precision_score(all_labels, all_probs),
        'sensitivity': sensitivity(all_labels, all_preds, all_probs),
        'specificity': specificity(all_labels, all_preds, all_probs),
        'ppv': ppv(all_labels, all_preds, all_probs),
        'npv': npv(all_labels, all_preds, all_probs),
    }

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    metrics['confusion_matrix'] = cm.tolist()
    metrics['tn'], metrics['fp'], metrics['fn'], metrics['tp'] = cm.ravel()

    # Bootstrapped CIs
    print("Computing bootstrapped CIs (1000 iterations)...")
    ci_metrics = {}
    for name, fn in [
        ('roc_auc', lambda y, p, pr: roc_auc_score(y, pr)),
        ('accuracy', lambda y, p, pr: accuracy_score(y, p)),
        ('balanced_accuracy', lambda y, p, pr: balanced_accuracy_score(y, p)),
        ('sensitivity', sensitivity),
        ('specificity', specificity),
        ('ppv', ppv),
        ('npv', npv),
    ]:
        lower, upper = bootstrap_ci(all_labels, all_preds, all_probs, fn)
        if lower is not None:
            ci_metrics[f'{name}_ci_lower'] = lower
            ci_metrics[f'{name}_ci_upper'] = upper

    metrics.update(ci_metrics)

    # Per-class metrics
    report = classification_report(all_labels, all_preds, output_dict=True, zero_division=0)
    metrics['classification_report'] = report

    return metrics, all_labels, all_preds, all_probs, all_paths


def plot_confusion_matrix(cm, output_path, class_names=('Benign', 'Malignant')):
    """Plot and save confusion matrix."""
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_roc_curve(y_true, y_prob, output_path):
    """Plot ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f'ROC (AUC = {auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_pr_curve(y_true, y_prob, output_path):
    """Plot Precision-Recall curve."""
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)

    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, label=f'PR (AP = {ap:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_calibration(y_true, y_prob, output_path, n_bins=10):
    """Plot calibration curve (reliability diagram)."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    bin_centers = []
    bin_accuracies = []
    bin_counts = []

    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper)
        if in_bin.sum() > 0:
            bin_centers.append((bin_lower + bin_upper) / 2)
            bin_accuracies.append(y_true[in_bin].mean())
            bin_counts.append(in_bin.sum())

    plt.figure(figsize=(6, 5))
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Perfect calibration')
    plt.scatter(bin_centers, bin_accuracies, s=[c*2 for c in bin_counts], alpha=0.7)
    plt.plot(bin_centers, bin_accuracies, 'o-', label='Model')
    plt.xlabel('Mean Predicted Probability')
    plt.ylabel('Fraction of Positives')
    plt.title('Calibration Curve (Reliability Diagram)')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load model
    checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)
    config = checkpoint.get('config', {})

    model = get_model(
        model_type=config.get('model_type', 'transfer'),
        backbone=config.get('backbone', 'resnet50'),
        num_classes=config.get('num_classes', 2),
        pretrained=False,  # We load our own weights
        freeze_backbone=config.get('freeze_backbone', False),
        dropout=config.get('dropout', 0.3),
    ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded model from epoch {checkpoint.get('epoch', '?')}")

    # Data
    _, _, test_loader = get_dataloaders(
        split_file=args.split_file,
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        target_size=(args.img_size, args.img_size),
        resize_mode=config.get("resize_mode", "stretch"),
    )

    # Evaluate
    metrics, y_true, y_pred, y_prob, paths = evaluate_model(model, test_loader, device)

    # Save metrics
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "metrics.json", 'w') as f:
        # Convert numpy types
        def convert(obj):
            if isinstance(obj, (np.integer, np.floating)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [convert(v) for v in obj]
            return obj
        json.dump(convert(metrics), f, indent=2)

    # Plot figures
    plot_confusion_matrix(np.array(metrics['confusion_matrix']),
                          output_dir / "confusion_matrix.png")
    plot_roc_curve(y_true, y_prob, output_dir / "roc_curve.png")
    plot_pr_curve(y_true, y_prob, output_dir / "pr_curve.png")
    plot_calibration(y_true, y_prob, output_dir / "calibration_curve.png")

    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    for key in ['accuracy', 'balanced_accuracy', 'roc_auc', 'avg_precision',
                'sensitivity', 'specificity', 'ppv', 'npv']:
        val = metrics[key]
        ci_low = metrics.get(f'{key}_ci_lower')
        ci_up = metrics.get(f'{key}_ci_upper')
        if ci_low is not None:
            print(f"{key:>20}: {val:.4f}  (95% CI: [{ci_low:.4f}, {ci_up:.4f}])")
        else:
            print(f"{key:>20}: {val:.4f}")

    print(f"\nConfusion Matrix:")
    print(f"  TN={metrics['tn']}, FP={metrics['fp']}, FN={metrics['fn']}, TP={metrics['tp']}")
    print(f"\nFigures saved to: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--split_file", type=str, default="splits/patient_splits.csv")
    parser.add_argument("--data_root", type=str, default="data/cbis-ddsm")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="outputs/figures/evaluation")
    args = parser.parse_args()
    main(args)