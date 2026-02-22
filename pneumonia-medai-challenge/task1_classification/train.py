"""
Training Script for PneumoniaMNIST CNN Classifier
Supports configurable hyperparameters, early stopping, and LR scheduling.
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import accuracy_score, roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data.dataset import get_dataloaders
from task1_classification.model import PneumoniaClassifier

# ── Default Hyperparameters ────────────────────────────────────────────────────
DEFAULTS = dict(
    model_name   = "efficientnet_b0",
    epochs       = 15,
    batch_size   = 64,
    lr           = 1e-3,
    weight_decay = 1e-4,
    dropout      = 0.3,
    upscale      = 224,
    patience     = 5,          # early stopping patience
    save_dir     = os.path.join(os.path.dirname(__file__), "..", "models"),
    figures_dir  = os.path.join(os.path.dirname(__file__), "..", "reports", "figures"),
)


def parse_args():
    p = argparse.ArgumentParser(description="Train PneumoniaMNIST classifier")
    for k, v in DEFAULTS.items():
        p.add_argument(f"--{k}", type=type(v), default=v)
    return p.parse_args()


# ── Training Loop ──────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, all_preds, all_labels = 0.0, [], []
    for imgs, labels in loader:
        imgs   = imgs.to(device)
        labels = labels.squeeze().long().to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
        preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
    avg_loss = total_loss / len(loader.dataset)
    acc      = accuracy_score(all_labels, all_preds)
    return avg_loss, acc


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, all_preds, all_labels, all_probs = 0.0, [], [], []
    for imgs, labels in loader:
        imgs   = imgs.to(device)
        labels = labels.squeeze().long().to(device)
        outputs = model(imgs)
        loss    = criterion(outputs, labels)
        total_loss += loss.item() * imgs.size(0)
        probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
        preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs)
    avg_loss = total_loss / len(loader.dataset)
    acc      = accuracy_score(all_labels, all_preds)
    auc      = roc_auc_score(all_labels, all_probs)
    return avg_loss, acc, auc, np.array(all_labels), np.array(all_preds), np.array(all_probs)


def plot_training_curves(history: dict, save_path: str):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Training Curves — PneumoniaMNIST EfficientNet-B0", fontsize=14, fontweight="bold")

    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss
    axes[0].plot(epochs, history["train_loss"], "b-o", label="Train Loss", markersize=4)
    axes[0].plot(epochs, history["val_loss"],   "r-o", label="Val Loss",   markersize=4)
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    # Accuracy
    axes[1].plot(epochs, history["train_acc"], "b-o", label="Train Acc", markersize=4)
    axes[1].plot(epochs, history["val_acc"],   "r-o", label="Val Acc",   markersize=4)
    axes[1].set_title("Accuracy"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    # Val AUC
    axes[2].plot(epochs, history["val_auc"], "g-o", label="Val AUC", markersize=4)
    axes[2].set_title("Validation AUC"); axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("AUC")
    axes[2].legend(); axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Training curves saved: {save_path}")


# ── Main ───────────────────────────────────────────────────────────────────────
def main(cfg=None):
    if cfg is None:
        cfg = parse_args()
        cfg = vars(cfg)

    os.makedirs(cfg["save_dir"],    exist_ok=True)
    os.makedirs(cfg["figures_dir"], exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  PneumoniaMNIST CNN Training")
    print(f"{'='*60}")
    print(f"  Device      : {device}")
    print(f"  Model       : {cfg['model_name']}")
    print(f"  Epochs      : {cfg['epochs']}")
    print(f"  Batch size  : {cfg['batch_size']}")
    print(f"  LR          : {cfg['lr']}")
    print(f"{'='*60}\n")

    # Data
    print("Loading data...")
    train_loader, val_loader, _ = get_dataloaders(
        batch_size=cfg["batch_size"], upscale=cfg["upscale"])
    print(f"  Train: {len(train_loader.dataset)} images")
    print(f"  Val  : {len(val_loader.dataset)} images\n")

    # Model
    model = PneumoniaClassifier(
        model_name=cfg["model_name"],
        num_classes=2,
        pretrained=True,
        dropout=cfg["dropout"],
    ).to(device)
    print(f"  Parameters: {model.get_num_params():,}\n")

    # Loss, optimizer, scheduler
    # Use class weights to handle slight imbalance
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg["epochs"], eta_min=1e-6)

    # Training loop
    history = dict(train_loss=[], train_acc=[], val_loss=[], val_acc=[], val_auc=[])
    best_auc   = 0.0
    best_epoch = 0
    patience_counter = 0
    best_model_path  = os.path.join(cfg["save_dir"], "best_model.pth")

    start_time = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_auc, _, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_auc"].append(val_auc)

        elapsed = time.time() - t0
        print(f"Epoch {epoch:02d}/{cfg['epochs']} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} AUC: {val_auc:.4f} | "
              f"LR: {scheduler.get_last_lr()[0]:.2e} | {elapsed:.1f}s")

        # Save best model
        if val_auc > best_auc:
            best_auc   = val_auc
            best_epoch = epoch
            patience_counter = 0
            torch.save({
                "epoch"      : epoch,
                "model_state": model.state_dict(),
                "optimizer"  : optimizer.state_dict(),
                "val_auc"    : val_auc,
                "val_acc"    : val_acc,
                "config"     : cfg,
            }, best_model_path)
            print(f"  ✓ Best model saved (AUC={best_auc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= cfg["patience"]:
                print(f"\n  Early stopping at epoch {epoch} (no improvement for {cfg['patience']} epochs)")
                break

    total_time = time.time() - start_time
    print(f"\nTraining complete in {total_time/60:.1f} min")
    print(f"Best Val AUC: {best_auc:.4f} at epoch {best_epoch}")

    # Plot training curves
    curves_path = os.path.join(cfg["figures_dir"], "training_curves.png")
    plot_training_curves(history, curves_path)

    # Save history
    history_path = os.path.join(cfg["save_dir"], "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"  → History saved: {history_path}")

    return model, history, best_model_path


if __name__ == "__main__":
    main()