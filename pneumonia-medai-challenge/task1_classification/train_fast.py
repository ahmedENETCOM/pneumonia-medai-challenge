"""
Fast Training Script - optimized for CPU
Uses smaller image size and lightweight architecture for quick training.
"""

import os
import sys
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, roc_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from medmnist import PneumoniaMNIST

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ── Config ─────────────────────────────────────────────────────────────────────
UPSCALE     = 64       # fast on CPU
BATCH_SIZE  = 128
EPOCHS      = 20
LR          = 3e-3
DATA_DIR    = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
MODELS_DIR  = os.path.join(os.path.dirname(__file__), "..", "models")
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "reports", "figures")
CLASS_NAMES = ["Normal", "Pneumonia"]

os.makedirs(DATA_DIR,    exist_ok=True)
os.makedirs(MODELS_DIR,  exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


# ── Lightweight CNN ─────────────────────────────────────────────────────────────
class PneumoniaCNN(nn.Module):
    """
    Custom lightweight CNN for PneumoniaMNIST.
    Architecture: 4 conv blocks + global avg pool + classifier
    Designed to be fast on CPU while achieving strong performance.
    """
    def __init__(self, num_classes=2, dropout=0.4):
        super().__init__()
        def conv_block(in_ch, out_ch, pool=True):
            layers = [
                nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ]
            if pool:
                layers.append(nn.MaxPool2d(2))
            return nn.Sequential(*layers)

        self.features = nn.Sequential(
            conv_block(3,   32),   # 64→32
            conv_block(32,  64),   # 32→16
            conv_block(64,  128),  # 16→8
            conv_block(128, 256),  # 8→4
        )
        self.gap  = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.head(self.gap(self.features(x)))

    def get_num_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── Data ────────────────────────────────────────────────────────────────────────
def get_loaders(upscale=UPSCALE, batch_size=BATCH_SIZE):
    mean, std = (0.5,), (0.5,)
    train_tf = transforms.Compose([
        transforms.Resize((upscale, upscale)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((upscale, upscale)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    kw = dict(download=True, root=DATA_DIR, as_rgb=True)
    train_ds = PneumoniaMNIST(split="train", transform=train_tf, **kw)
    val_ds   = PneumoniaMNIST(split="val",   transform=eval_tf,  **kw)
    test_ds  = PneumoniaMNIST(split="test",  transform=eval_tf,  **kw)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0)
    print(f"  Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")
    return train_loader, val_loader, test_loader, test_ds


# ── Train / Eval ────────────────────────────────────────────────────────────────
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, preds_all, labels_all = 0.0, [], []
    for imgs, labels in loader:
        imgs   = imgs.to(device)
        labels = labels.squeeze().long().to(device)
        optimizer.zero_grad()
        out  = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
        preds_all.extend(out.argmax(1).cpu().numpy())
        labels_all.extend(labels.cpu().numpy())
    return total_loss / len(loader.dataset), accuracy_score(labels_all, preds_all)


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, preds_all, labels_all, probs_all = 0.0, [], [], []
    for imgs, labels in loader:
        imgs   = imgs.to(device)
        labels = labels.squeeze().long().to(device)
        out    = model(imgs)
        loss   = criterion(out, labels)
        total_loss += loss.item() * imgs.size(0)
        probs  = torch.softmax(out, 1)[:, 1].cpu().numpy()
        preds_all.extend(out.argmax(1).cpu().numpy())
        labels_all.extend(labels.cpu().numpy())
        probs_all.extend(probs)
    la, pr, pb = np.array(labels_all), np.array(preds_all), np.array(probs_all)
    return (total_loss / len(loader.dataset),
            accuracy_score(la, pr), roc_auc_score(la, pb), la, pr, pb)


# ── Visualizations ──────────────────────────────────────────────────────────────
def save_training_curves(history):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Training Curves — PneumoniaMNIST CNN", fontsize=14, fontweight="bold")
    ep = range(1, len(history["train_loss"]) + 1)
    axes[0].plot(ep, history["train_loss"], "b-o", ms=4, label="Train")
    axes[0].plot(ep, history["val_loss"],   "r-o", ms=4, label="Val")
    axes[0].set_title("Loss"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(ep, history["train_acc"],  "b-o", ms=4, label="Train")
    axes[1].plot(ep, history["val_acc"],    "r-o", ms=4, label="Val")
    axes[1].set_title("Accuracy"); axes[1].legend(); axes[1].grid(alpha=0.3)
    axes[2].plot(ep, history["val_auc"],    "g-o", ms=4, label="Val AUC")
    axes[2].set_title("Val AUC"); axes[2].legend(); axes[2].grid(alpha=0.3)
    plt.tight_layout()
    p = os.path.join(FIGURES_DIR, "training_curves.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  → Training curves: {p}")


def save_confusion_matrix(labels, preds):
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                linewidths=0.5, ax=ax, annot_kws={"size": 16})
    ax.set_xlabel("Predicted", fontsize=13); ax.set_ylabel("True", fontsize=13)
    ax.set_title("Confusion Matrix — Test Set", fontsize=14, fontweight="bold")
    total = cm.sum()
    for i in range(2):
        for j in range(2):
            ax.text(j+0.5, i+0.72, f"({cm[i,j]/total*100:.1f}%)",
                    ha="center", va="center", fontsize=10, color="gray")
    plt.tight_layout()
    p = os.path.join(FIGURES_DIR, "confusion_matrix.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  → Confusion matrix: {p}")
    return cm


def save_roc_curve(labels, probs, auc):
    fpr, tpr, thr = roc_curve(labels, probs)
    best = np.argmax(tpr - fpr)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color="darkorange", lw=2, label=f"AUC = {auc:.4f}")
    ax.plot([0,1],[0,1], "navy", lw=1.5, ls="--", label="Random")
    ax.scatter(fpr[best], tpr[best], color="red", s=80, zorder=5,
               label=f"Best thr={thr[best]:.2f}")
    ax.set_xlabel("FPR", fontsize=13); ax.set_ylabel("TPR", fontsize=13)
    ax.set_title("ROC Curve — Test Set", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    plt.tight_layout()
    p = os.path.join(FIGURES_DIR, "roc_curve.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  → ROC curve: {p}")


def save_metrics_bar(metrics):
    names  = ["Accuracy", "Precision", "Recall", "F1-Score", "AUC"]
    values = [metrics["accuracy"], metrics["precision"],
              metrics["recall"],   metrics["f1"],       metrics["auc"]]
    colors = ["#4C72B0","#DD8452","#55A868","#C44E52","#8172B2"]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(names, values, color=colors, edgecolor="white", lw=1.2)
    ax.set_ylim(0, 1.12); ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Classification Metrics — Test Set", fontsize=14, fontweight="bold")
    ax.axhline(0.9, color="gray", ls="--", alpha=0.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                f"{val:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    p = os.path.join(FIGURES_DIR, "metrics_bar.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  → Metrics bar: {p}")


def save_sample_predictions(test_ds, model, device, n=16):
    model.eval()
    eval_tf = transforms.Compose([
        transforms.Resize((UPSCALE, UPSCALE)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    raw_ds = PneumoniaMNIST(split="test", transform=eval_tf,
                             download=True, root=DATA_DIR, as_rgb=True)

    correct_imgs, wrong_imgs = [], []
    with torch.no_grad():
        for i in range(len(raw_ds)):
            img, lbl = raw_ds[i]
            lbl = int(lbl)
            out  = model(img.unsqueeze(0).to(device))
            pred = int(out.argmax(1).item())
            prob = float(torch.softmax(out, 1)[0, 1].item())
            entry = (img, lbl, pred, prob)
            if pred == lbl and len(correct_imgs) < 8:
                correct_imgs.append(entry)
            elif pred != lbl and len(wrong_imgs) < 8:
                wrong_imgs.append(entry)
            if len(correct_imgs) == 8 and len(wrong_imgs) == 8:
                break

    fig, axes = plt.subplots(2, 8, figsize=(20, 6))
    fig.suptitle("Sample Predictions (Green=Correct, Red=Wrong)", fontsize=13, fontweight="bold")

    def show(ax, img, true_l, pred_l, prob, ok):
        img_np = img.numpy().transpose(1,2,0)
        img_np = (img_np * 0.5 + 0.5).clip(0,1)
        ax.imshow(img_np[:,:,0], cmap="gray")
        color = "green" if ok else "red"
        ax.set_title(f"T:{CLASS_NAMES[true_l][0]} P:{CLASS_NAMES[pred_l][0]}\n{prob:.2f}",
                     fontsize=8, color=color)
        ax.axis("off")

    for col, (img, tl, pl, pb) in enumerate(correct_imgs):
        show(axes[0][col], img, tl, pl, pb, True)
    for col, (img, tl, pl, pb) in enumerate(wrong_imgs):
        show(axes[1][col], img, tl, pl, pb, False)

    axes[0][0].set_ylabel("Correct",  fontsize=10)
    axes[1][0].set_ylabel("Failures", fontsize=10)
    plt.tight_layout()
    p = os.path.join(FIGURES_DIR, "sample_predictions.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  → Sample predictions: {p}")

    # Detailed failure analysis
    if wrong_imgs:
        n_fail = len(wrong_imgs)
        cols = min(4, n_fail)
        rows = (n_fail + cols - 1) // cols
        fig2, axes2 = plt.subplots(rows, cols, figsize=(cols*3, rows*3.5))
        fig2.suptitle("Failure Case Analysis", fontsize=14, fontweight="bold")
        axes2 = np.array(axes2).flatten()
        for k, (img, tl, pl, pb) in enumerate(wrong_imgs):
            img_np = img.numpy().transpose(1,2,0)
            img_np = (img_np*0.5+0.5).clip(0,1)
            axes2[k].imshow(img_np[:,:,0], cmap="gray")
            axes2[k].set_title(
                f"True: {CLASS_NAMES[tl]}\nPred: {CLASS_NAMES[pl]}\nConf: {pb:.3f}",
                fontsize=9, color="red")
            axes2[k].axis("off")
        for k in range(n_fail, len(axes2)):
            axes2[k].axis("off")
        plt.tight_layout()
        p2 = os.path.join(FIGURES_DIR, "failure_analysis.png")
        plt.savefig(p2, dpi=150, bbox_inches="tight"); plt.close()
        print(f"  → Failure analysis: {p2}")


def save_sample_grid(test_ds):
    """Save a grid of sample images for the report."""
    fig, axes = plt.subplots(2, 8, figsize=(16, 5))
    fig.suptitle("PneumoniaMNIST — Sample Images", fontsize=14, fontweight="bold")
    shown = {0: 0, 1: 0}
    idx = 0
    while (shown[0] < 8 or shown[1] < 8) and idx < len(test_ds):
        img, lbl = test_ds[idx]
        lbl = int(lbl)
        if shown[lbl] < 8:
            col = shown[lbl]
            ax  = axes[lbl][col]
            img_np = img.numpy().transpose(1,2,0)
            img_np = (img_np*0.5+0.5).clip(0,1)
            ax.imshow(img_np[:,:,0], cmap="gray")
            ax.set_title(CLASS_NAMES[lbl], fontsize=8)
            ax.axis("off")
            shown[lbl] += 1
        idx += 1
    plt.tight_layout()
    p = os.path.join(FIGURES_DIR, "sample_grid.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  → Sample grid: {p}")


# ── Main ────────────────────────────────────────────────────────────────────────
def main():
    device = torch.device("cpu")
    print(f"\n{'='*60}")
    print(f"  PneumoniaMNIST — Fast CNN Training (CPU)")
    print(f"{'='*60}")
    print(f"  Image size : {UPSCALE}x{UPSCALE}")
    print(f"  Epochs     : {EPOCHS}")
    print(f"  Batch size : {BATCH_SIZE}")
    print(f"  LR         : {LR}")
    print(f"{'='*60}\n")

    print("Loading data...")
    train_loader, val_loader, test_loader, test_ds = get_loaders()

    model = PneumoniaCNN(num_classes=2, dropout=0.4).to(device)
    print(f"\nModel parameters: {model.get_num_params():,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

    history = dict(train_loss=[], train_acc=[], val_loss=[], val_acc=[], val_auc=[])
    best_auc, best_epoch, patience_cnt = 0.0, 0, 0
    best_path = os.path.join(MODELS_DIR, "best_model.pth")

    print("\nStarting training...\n")
    t_start = time.time()

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        vl_loss, vl_acc, vl_auc, _, _, _ = eval_epoch(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(vl_loss)
        history["val_acc"].append(vl_acc)
        history["val_auc"].append(vl_auc)

        marker = ""
        if vl_auc > best_auc:
            best_auc = vl_auc; best_epoch = epoch; patience_cnt = 0
            torch.save({
                "epoch": epoch, "model_state": model.state_dict(),
                "val_auc": vl_auc, "val_acc": vl_acc,
                "config": {"model_name": "custom_cnn", "batch_size": BATCH_SIZE,
                           "upscale": UPSCALE, "dropout": 0.4}
            }, best_path)
            marker = " ✓ BEST"
        else:
            patience_cnt += 1

        print(f"Ep {epoch:02d}/{EPOCHS} | "
              f"TrLoss:{tr_loss:.4f} TrAcc:{tr_acc:.4f} | "
              f"VlLoss:{vl_loss:.4f} VlAcc:{vl_acc:.4f} VlAUC:{vl_auc:.4f} | "
              f"{time.time()-t0:.1f}s{marker}")

        if patience_cnt >= 5:
            print(f"\nEarly stopping at epoch {epoch}")
            break

    total = time.time() - t_start
    print(f"\nTraining done in {total/60:.1f} min | Best AUC: {best_auc:.4f} @ epoch {best_epoch}")

    # Save history
    with open(os.path.join(MODELS_DIR, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    # ── Evaluation on test set ──────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  EVALUATION ON TEST SET")
    print("="*60)

    # Load best model
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])

    _, _, _, labels, preds, probs = eval_epoch(model, test_loader, criterion, device)

    metrics = {
        "accuracy" : float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall"   : float(recall_score(labels, preds, zero_division=0)),
        "f1"       : float(f1_score(labels, preds, zero_division=0)),
        "auc"      : float(roc_auc_score(labels, probs)),
    }

    print(classification_report(labels, preds, target_names=CLASS_NAMES))
    print(f"  AUC-ROC : {metrics['auc']:.4f}")

    with open(os.path.join(MODELS_DIR, "test_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # ── Generate all visualizations ─────────────────────────────────────────────
    print("\nGenerating visualizations...")
    save_training_curves(history)
    save_confusion_matrix(labels, preds)
    save_roc_curve(labels, probs, metrics["auc"])
    save_metrics_bar(metrics)
    save_sample_predictions(test_ds, model, device)
    save_sample_grid(test_ds)

    print(f"\n{'='*60}")
    print(f"  FINAL RESULTS")
    print(f"{'='*60}")
    for k, v in metrics.items():
        print(f"  {k:12s}: {v:.4f}")
    print(f"{'='*60}")
    print("\nTRAINING_AND_EVAL_COMPLETE")
    return metrics


if __name__ == "__main__":
    main()