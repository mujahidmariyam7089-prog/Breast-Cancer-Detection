"""
Training script with validation, early stopping, and TensorBoard logging.
"""
import os
import random
import argparse
from pathlib import Path
import json
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score

import sys
sys.path.append(str(Path(__file__).parent.parent))

from models.baseline_cnn import get_model
from data.dataset import get_dataloaders


class EarlyStopping:
    """Early stopping based on validation metric."""

    def __init__(self, patience=10, mode='max', min_delta=1e-4):
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.best_score = None
        self.counter = 0
        self.early_stop = False

    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop


def train_one_epoch(model, loader, criterion, optimizer, device, scheduler=None):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    all_probs = []

    for images, labels, _ in tqdm(loader, desc="Training", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

        probs = torch.softmax(outputs, dim=1)[:, 1].detach().cpu().numpy()
        preds = outputs.argmax(dim=1).detach().cpu().numpy()

        all_probs.extend(probs)
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    if scheduler:
        scheduler.step()

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    bal_acc = balanced_accuracy_score(all_labels, all_preds)
    auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.0

    return avg_loss, acc, bal_acc, auc


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Validate model."""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    all_probs = []

    for images, labels, _ in tqdm(loader, desc="Validation", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)

        probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
        preds = outputs.argmax(dim=1).cpu().numpy()

        all_probs.extend(probs)
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    bal_acc = balanced_accuracy_score(all_labels, all_preds)
    auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.0

    return avg_loss, acc, bal_acc, auc


def set_seed(seed):
    """Fix random seeds (weight init, data order, augmentation). Not bit-exact on GPU."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main(args):
    set_seed(args.seed)
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{args.model_type}_{args.backbone}_{args.resize_mode}_s{args.seed}_{timestamp}"
    output_dir = Path(args.output_dir) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # TensorBoard
    writer = SummaryWriter(log_dir=output_dir / "logs")

    # Save config
    config = vars(args)
    config['device'] = str(device)
    config['run_name'] = run_name
    with open(output_dir / "config.json", 'w') as f:
        json.dump(config, f, indent=2)

    # Data
    print("\n📊 Loading data...")
    train_loader, val_loader, test_loader = get_dataloaders(
        split_file=args.split_file,
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        target_size=(args.img_size, args.img_size),
        resize_mode=args.resize_mode,
    )

    # Model
    print(f"\n🏗️  Building model: {args.model_type} ({args.backbone})")
    model = get_model(
        model_type=args.model_type,
        backbone=args.backbone,
        num_classes=args.num_classes,
        pretrained=args.pretrained,
        freeze_backbone=args.freeze_backbone,
        dropout=args.dropout,
    ).to(device)

    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # Loss, optimizer, scheduler
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=args.t0, T_mult=1, eta_min=args.min_lr
    )

    early_stopping = EarlyStopping(patience=args.patience, mode='max')

    # Training loop
    print(f"\n🚀 Starting training for {args.epochs} epochs...")
    best_auc = 0

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")

        train_loss, train_acc, train_bal_acc, train_auc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scheduler
        )

        val_loss, val_acc, val_bal_acc, val_auc = validate(
            model, val_loader, criterion, device
        )

        # Log to TensorBoard
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('Accuracy/train', train_acc, epoch)
        writer.add_scalar('Accuracy/val', val_acc, epoch)
        writer.add_scalar('BalancedAccuracy/train', train_bal_acc, epoch)
        writer.add_scalar('BalancedAccuracy/val', val_bal_acc, epoch)
        writer.add_scalar('AUC/train', train_auc, epoch)
        writer.add_scalar('AUC/val', val_auc, epoch)
        writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)

        print(f"Train: Loss={train_loss:.4f}, Acc={train_acc:.4f}, BalAcc={train_bal_acc:.4f}, AUC={train_auc:.4f}")
        print(f"Val:   Loss={val_loss:.4f}, Acc={val_acc:.4f}, BalAcc={val_bal_acc:.4f}, AUC={val_auc:.4f}")

        # Save best model
        if val_auc > best_auc:
            best_auc = val_auc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_auc': float(val_auc),
                'val_acc': float(val_acc),
                'config': config,
            }, output_dir / "best_model.pt")
            print(f"  ✅ Saved best model (AUC={val_auc:.4f})")

        # Early stopping
        if early_stopping(val_auc):
            print(f"\n⏹️ Early stopping triggered at epoch {epoch+1}")
            break

    writer.close()

    # Final evaluation on test set
    print("\n📊 Final evaluation on test set...")
    checkpoint = torch.load(output_dir / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    test_loss, test_acc, test_bal_acc, test_auc = validate(model, test_loader, criterion, device)

    print(f"Test: Loss={test_loss:.4f}, Acc={test_acc:.4f}, BalAcc={test_bal_acc:.4f}, AUC={test_auc:.4f}")

    # Save results
    results = {
        'best_val_auc': best_auc,
        'test_loss': test_loss,
        'test_acc': test_acc,
        'test_bal_acc': test_bal_acc,
        'test_auc': test_auc,
        'best_epoch': checkpoint['epoch'],
    }
    with open(output_dir / "results.json", 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n✅ Training complete! Results saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CBIS-DDSM model")

    # Data
    parser.add_argument("--split_file", type=str, default="splits/patient_splits.csv")
    parser.add_argument("--data_root", type=str, default="data/cbis-ddsm")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resize_mode", type=str, default="stretch", choices=["stretch", "pad"])

    # Model
    parser.add_argument("--model_type", type=str, default="transfer", choices=["simple", "transfer"])
    parser.add_argument("--backbone", type=str, default="resnet50")
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--pretrained", action="store_true", default=True)
    parser.add_argument("--freeze_backbone", action="store_true")
    parser.add_argument("--dropout", type=float, default=0.3)

    # Training
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--t0", type=int, default=10)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--num_workers", type=int, default=0)

    # Output
    parser.add_argument("--output_dir", type=str, default="outputs/models")

    args = parser.parse_args()
    main(args)