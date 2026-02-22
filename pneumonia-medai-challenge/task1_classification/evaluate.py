"""
Evaluation Script for PneumoniaMNIST CNN Classifier
Generates all metrics, confusion matrix, ROC curve, and failure case analysis.
"""

import os
import sys
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data.dataset import get_dataloaders, get_datasets, IMAGE_SIZE
from task1_classification.model import PneumoniaClassifier

CLASS_NAMES  = ["Normal", "Pneumonia"]
FIGURES_DIR  = os.path.join(os.path.dirname(__file__), "..", "reports", "figures")
MODELS_DIR   = os.path.join(os.path.dirname(__file__), "..", "models")


# ── Load Model ─────────────────────────────────────────────────────────────────
def load_model(checkpoint_path: str, device: torch.device) -> PneumoniaClassifier:
    ckpt  = torch.load(checkpoint_path, map_location=device)
    cfg   = ckpt["config"]
    model = PneumoniaClassifier(
        model_name=cfg["model_name"],
        num_classes=2,
        pretrained=False,
        dropout=cfg["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded model from {checkpoint_path}  (epoch {ckpt['epoch']}, val AUC={ckpt['val_auc']:.4f})")
    return model, cfg


# ── Full Evaluation ─────────────────────────────────────────────────────────────
@torch.no_grad()
def run_evaluation(model, loader, device):
    all_labels, all_preds, all_probs, all_imgs = [], [], [], []
    for imgs, labels in loader:
        imgs_dev = imgs.to(device)
        labels   = labels.squeeze().long()
        outputs  = model(imgs_dev)
        probs    = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
        preds    = outputs.argmax(dim=1).cpu().numpy()
        all_labels.extend(labels.numpy())
        all_preds.extend(preds)
        all_probs.extend(probs)
        all_imgs.append(imgs.cpu())
    all_imgs = torch.cat(all_imgs, dim=0)
    return (np.array(all_labels), np.array(all_preds),
            np.array(all_probs), all_imgs)


def compute_metrics(labels, preds, probs):
    metrics = {
        "accuracy" : accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall"   : recall_score(labels, preds, zero_division=0),
        "f1"       : f1_score(labels, preds, zero_division=0),
        "auc"      : roc_auc_score(labels, probs),
    }
    return metrics


# ── Visualizations ─────────────────────────────────────────────────────────────
def plot_confusion_matrix(labels, preds, save_path):
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                linewidths=0.5, ax=ax, annot_kws={"size": 16})
    ax.set_xlabel("Predicted Label", fontsize=13)
    ax.set_ylabel("True Label",      fontsize=13)
    ax.set_title("Confusion Matrix — PneumoniaMNIST Test Set", fontsize=14, fontweight="bold")
    # Add percentage annotations
    total = cm.sum()
    for i in range(2):
        for j in range(2):
            ax.text(j + 0.5, i + 0.72, f"({cm[i,j]/total*100:.1f}%)",
                    ha="center", va="center", fontsize=10, color="gray")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Confusion matrix saved: {save_path}")
    return cm


def plot_roc_curve(labels, probs, auc_score, save_path):
    fpr, tpr, thresholds = roc_curve(labels, probs)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color="darkorange", lw=2,
            label=f"ROC Curve (AUC = {auc_score:.4f})")
    ax.plot([0, 1], [0, 1], color="navy", lw=1.5, linestyle="--", label="Random Classifier")
    # Mark optimal threshold (Youden's J)
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    ax.scatter(fpr[best_idx], tpr[best_idx], color="red", s=80, zorder=5,
               label=f"Best Threshold = {thresholds[best_idx]:.2f}")
    ax.set_xlim([0.0, 1.0]); ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate",  fontsize=13)
    ax.set_title("ROC Curve — PneumoniaMNIST Test Set", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → ROC curve saved: {save_path}")


def plot_sample_predictions(imgs, labels, preds, probs, save_path, n=16):
    """Show a grid of correct and incorrect predictions."""
    fig, axes = plt.subplots(2, 8, figsize=(20, 6))
    fig.suptitle("Sample Predictions (Green=Correct, Red=Wrong)", fontsize=13, fontweight="bold")

    correct_idx = np.where(labels == preds)[0]
    wrong_idx   = np.where(labels != preds)[0]

    def show_img(ax, img_tensor, true_lbl, pred_lbl, prob, correct):
        img = img_tensor.numpy().transpose(1, 2, 0)
        img = (img * 0.5 + 0.5).clip(0, 1)
        ax.imshow(img[:, :, 0], cmap="gray")
        color = "green" if correct else "red"
        ax.set_title(f"T:{CLASS_NAMES[true_lbl][0]} P:{CLASS_NAMES[pred_lbl][0]}\n{prob:.2f}",
                     fontsize=8, color=color)
        ax.axis("off")
        for spine in ax.spines.values():
            spine.set_edgecolor(color); spine.set_linewidth(2)

    # Row 0: correct predictions
    for col in range(8):
        if col < len(correct_idx):
            i = correct_idx[col]
            show_img(axes[0][col], imgs[i], labels[i], preds[i], probs[i], True)
        else:
            axes[0][col].axis("off")
    axes[0][0].set_ylabel("Correct", fontsize=10, rotation=90)

    # Row 1: failure cases
    for col in range(8):
        if col < len(wrong_idx):
            i = wrong_idx[col]
            show_img(axes[1][col], imgs[i], labels[i], preds[i], probs[i], False)
        else:
            axes[1][col].axis("off")
    axes[1][0].set_ylabel("Failures", fontsize=10, rotation=90)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Sample predictions saved: {save_path}")
    return wrong_idx


def plot_failure_analysis(imgs, labels, preds, probs, wrong_idx, save_path, n=12):
    """Detailed failure case analysis grid."""
    n = min(n, len(wrong_idx))
    cols = 6
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3.5))
    fig.suptitle("Failure Case Analysis — Misclassified Images", fontsize=14, fontweight="bold")
    axes = axes.flatten() if rows > 1 else [axes] if cols == 1 else axes.flatten()

    for k in range(n):
        i   = wrong_idx[k]
        img = imgs[i].numpy().transpose(1, 2, 0)
        img = (img * 0.5 + 0.5).clip(0, 1)
        axes[k].imshow(img[:, :, 0], cmap="gray")
        axes[k].set_title(
            f"True: {CLASS_NAMES[labels[i]]}\nPred: {CLASS_NAMES[preds[i]]}\nConf: {probs[i]:.3f}",
            fontsize=9, color="red"
        )
        axes[k].axis("off")

    for k in range(n, len(axes)):
        axes[k].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Failure analysis saved: {save_path}")


def plot_metrics_bar(metrics, save_path):
    """Bar chart of all classification metrics."""
    fig, ax = plt.subplots(figsize=(8, 5))
    names  = ["Accuracy", "Precision", "Recall", "F1-Score", "AUC"]
    values = [metrics["accuracy"], metrics["precision"],
              metrics["recall"],   metrics["f1"], metrics["auc"]]
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"]
    bars   = ax.bar(names, values, color=colors, edgecolor="white", linewidth=1.2)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Classification Metrics — Test Set", fontsize=14, fontweight="bold")
    ax.axhline(y=0.9, color="gray", linestyle="--", alpha=0.5, label="0.90 reference")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Metrics bar chart saved: {save_path}")


# ── Main ───────────────────────────────────────────────────────────────────────
def main(checkpoint_path: str = None):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if checkpoint_path is None:
        checkpoint_path = os.path.join(MODELS_DIR, "best_model.pth")

    print(f"\n{'='*60}")
    print(f"  PneumoniaMNIST — Full Evaluation")
    print(f"{'='*60}")

    model, cfg = load_model(checkpoint_path, device)

    print("\nLoading test data...")
    _, _, test_loader = get_dataloaders(
        batch_size=cfg["batch_size"], upscale=cfg["upscale"])
    print(f"  Test: {len(test_loader.dataset)} images\n")

    print("Running inference...")
    labels, preds, probs, imgs = run_evaluation(model, test_loader, device)

    print("\nComputing metrics...")
    metrics = compute_metrics(labels, preds, probs)

    print("\n" + "="*50)
    print("  CLASSIFICATION REPORT")
    print("="*50)
    print(classification_report(labels, preds, target_names=CLASS_NAMES))
    print(f"  AUC-ROC : {metrics['auc']:.4f}")
    print("="*50)

    # Save metrics JSON
    metrics_path = os.path.join(MODELS_DIR, "test_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump({k: float(v) for k, v in metrics.items()}, f, indent=2)
    print(f"\n  → Metrics saved: {metrics_path}")

    # Generate all visualizations
    print("\nGenerating visualizations...")
    cm = plot_confusion_matrix(labels, preds,
             os.path.join(FIGURES_DIR, "confusion_matrix.png"))
    plot_roc_curve(labels, probs, metrics["auc"],
             os.path.join(FIGURES_DIR, "roc_curve.png"))
    wrong_idx = plot_sample_predictions(imgs, labels, preds, probs,
             os.path.join(FIGURES_DIR, "sample_predictions.png"))
    plot_failure_analysis(imgs, labels, preds, probs, wrong_idx,
             os.path.join(FIGURES_DIR, "failure_analysis.png"))
    plot_metrics_bar(metrics,
             os.path.join(FIGURES_DIR, "metrics_bar.png"))

    print(f"\n✅ Evaluation complete!")
    print(f"   Accuracy  : {metrics['accuracy']:.4f}")
    print(f"   Precision : {metrics['precision']:.4f}")
    print(f"   Recall    : {metrics['recall']:.4f}")
    print(f"   F1-Score  : {metrics['f1']:.4f}")
    print(f"   AUC-ROC   : {metrics['auc']:.4f}")
    print(f"   Failures  : {len(wrong_idx)}/{len(labels)} ({len(wrong_idx)/len(labels)*100:.1f}%)")

    return metrics, labels, preds, probs, imgs, wrong_idx


if __name__ == "__main__":
    main()