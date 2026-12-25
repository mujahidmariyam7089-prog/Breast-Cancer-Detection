"""
Baseline CNN models for CBIS-DDSM.
Start simple, then move to transfer learning.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class SimpleCNN(nn.Module):
    """Simple CNN from scratch - good for debugging pipeline."""

    def __init__(self, num_classes=2, in_channels=3, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 224 -> 112
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout),

            # Block 2: 112 -> 56
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout),

            # Block 3: 56 -> 28
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout),

            # Block 4: 28 -> 14
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def get_pretrained_model(model_name: str, num_classes: int = 2, pretrained: bool = True):
    """Get a pretrained model from timm with modified classifier."""
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
    return model


class TransferLearningModel(nn.Module):
    """Wrapper for transfer learning with flexible backbones."""

    def __init__(
        self,
        backbone: str = "resnet50",
        num_classes: int = 2,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.backbone_name = backbone

        # Load pretrained model
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, global_pool='')
        self.feature_dim = self.backbone.num_features

        # Custom classifier head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

        if freeze_backbone:
            self.freeze_backbone()

    def freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = True

    def forward(self, x):
        features = self.backbone(x)
        out = self.classifier(features)
        return out


def get_model(model_type: str = "transfer", **kwargs) -> nn.Module:
    """Factory function to get model by type."""
    if model_type == "simple":
        # SimpleCNN only accepts these two options (ignore backbone/pretrained/etc.)
        return SimpleCNN(num_classes=kwargs.get("num_classes", 2),
                         dropout=kwargs.get("dropout", 0.3))
    elif model_type == "transfer":
        return TransferLearningModel(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


if __name__ == "__main__":
    # Test models
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Simple CNN
    model1 = SimpleCNN(num_classes=2).to(device)
    x = torch.randn(2, 3, 224, 224).to(device)
    out = model1(x)
    print(f"SimpleCNN: {out.shape}")
    print(f"Params: {sum(p.numel() for p in model1.parameters()):,}")

    # Transfer learning
    model2 = TransferLearningModel(backbone="resnet50", num_classes=2).to(device)
    out = model2(x)
    print(f"\nResNet50: {out.shape}")
    print(f"Params: {sum(p.numel() for p in model2.parameters()):,}")

    model3 = TransferLearningModel(backbone="efficientnet_b0", num_classes=2).to(device)
    out = model3(x)
    print(f"\nEfficientNet-B0: {out.shape}")
    print(f"Params: {sum(p.numel() for p in model3.parameters()):,}")