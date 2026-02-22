"""
PneumoniaMNIST Data Pipeline
Handles loading, preprocessing, and augmentation of the dataset.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import medmnist
from medmnist import PneumoniaMNIST
import matplotlib.pyplot as plt
import os

# ── Constants ──────────────────────────────────────────────────────────────────
DATA_DIR   = os.path.join(os.path.dirname(__file__), "raw")
IMAGE_SIZE = 28          # native resolution; upscale for ViT/EfficientNet
UPSCALE    = 224         # target size for pretrained backbones
BATCH_SIZE = 64
NUM_WORKERS = 0          # keep 0 for Colab / CPU environments

# ── Transforms ─────────────────────────────────────────────────────────────────
def get_transforms(split: str = "train", upscale: int = UPSCALE):
    """
    Returns appropriate transforms for each split.
    - Train: resize + augmentation + normalize
    - Val/Test: resize + normalize only
    """
    mean = (0.5,)
    std  = (0.5,)

    if split == "train":
        return transforms.Compose([
            transforms.Resize((upscale, upscale)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((upscale, upscale)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])


def get_datasets(upscale: int = UPSCALE, download: bool = True):
    """Load PneumoniaMNIST train / val / test splits."""
    os.makedirs(DATA_DIR, exist_ok=True)
    train_ds = PneumoniaMNIST(split="train", transform=get_transforms("train", upscale),
                               download=download, root=DATA_DIR, as_rgb=True)
    val_ds   = PneumoniaMNIST(split="val",   transform=get_transforms("val",   upscale),
                               download=download, root=DATA_DIR, as_rgb=True)
    test_ds  = PneumoniaMNIST(split="test",  transform=get_transforms("test",  upscale),
                               download=download, root=DATA_DIR, as_rgb=True)
    return train_ds, val_ds, test_ds


def get_dataloaders(batch_size: int = BATCH_SIZE, upscale: int = UPSCALE):
    """Return DataLoaders for all splits."""
    train_ds, val_ds, test_ds = get_datasets(upscale=upscale)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=False)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=False)
    return train_loader, val_loader, test_loader


def visualize_samples(save_path: str = None):
    """Plot a grid of sample images from the training set."""
    _, _, test_ds = get_datasets(upscale=IMAGE_SIZE)   # native size for display
    fig, axes = plt.subplots(2, 8, figsize=(16, 5))
    fig.suptitle("PneumoniaMNIST — Sample Images", fontsize=14, fontweight="bold")

    class_names = ["Normal", "Pneumonia"]
    shown = {0: 0, 1: 0}
    idx = 0
    while shown[0] < 8 or shown[1] < 8:
        img, label = test_ds[idx]
        lbl = int(label)
        if shown[lbl] < 8:
            col = shown[lbl]
            ax  = axes[lbl][col]
            # img is a tensor [C,H,W] normalised → denormalise for display
            img_np = img.numpy().transpose(1, 2, 0)
            img_np = (img_np * 0.5 + 0.5).clip(0, 1)
            ax.imshow(img_np[:, :, 0], cmap="gray")
            ax.set_title(class_names[lbl], fontsize=8)
            ax.axis("off")
            shown[lbl] += 1
        idx += 1

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved sample grid → {save_path}")
    plt.close()


if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_dataloaders()
    print(f"Train batches : {len(train_loader)}")
    print(f"Val   batches : {len(val_loader)}")
    print(f"Test  batches : {len(test_loader)}")
    imgs, labels = next(iter(train_loader))
    print(f"Batch shape   : {imgs.shape}  |  Labels: {labels.shape}")
    print(f"Label dist    : Normal={int((labels==0).sum())}  Pneumonia={int((labels==1).sum())}")