"""
Model Architecture for PneumoniaMNIST Classification
Uses EfficientNet-B0 (pretrained) as backbone with custom classifier head.
Justification: EfficientNet-B0 offers excellent accuracy/efficiency trade-off,
works well on small medical images when upscaled, and is fast on CPU.
"""

import torch
import torch.nn as nn
import timm


def build_model(model_name: str = "efficientnet_b0", num_classes: int = 2,
                pretrained: bool = True, dropout: float = 0.3) -> nn.Module:
    """
    Build classifier using a pretrained backbone from timm.

    Args:
        model_name : timm model identifier
        num_classes: number of output classes (2 for binary)
        pretrained : use ImageNet pretrained weights
        dropout    : dropout rate before classifier head

    Returns:
        nn.Module ready for training
    """
    model = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=dropout,
        in_chans=3,          # we load images as RGB (grayscale replicated)
    )
    return model


class PneumoniaClassifier(nn.Module):
    """
    Wrapper around timm backbone with convenience methods.
    """
    def __init__(self, model_name: str = "efficientnet_b0",
                 num_classes: int = 2, pretrained: bool = True,
                 dropout: float = 0.3):
        super().__init__()
        self.backbone = build_model(model_name, num_classes, pretrained, dropout)
        self.model_name = model_name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def get_num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def freeze_backbone(self):
        """Freeze all layers except the classifier head."""
        for name, param in self.backbone.named_parameters():
            if "classifier" not in name and "head" not in name:
                param.requires_grad = False

    def unfreeze_all(self):
        """Unfreeze all parameters for fine-tuning."""
        for param in self.parameters():
            param.requires_grad = True

    def describe(self):
        print(f"Model       : {self.model_name}")
        print(f"Parameters  : {self.get_num_params():,}")
        print(f"Architecture:\n{self.backbone}")


if __name__ == "__main__":
    model = PneumoniaClassifier(pretrained=False)
    model.describe()
    x = torch.randn(4, 3, 224, 224)
    out = model(x)
    print(f"\nInput  shape: {x.shape}")
    print(f"Output shape: {out.shape}")