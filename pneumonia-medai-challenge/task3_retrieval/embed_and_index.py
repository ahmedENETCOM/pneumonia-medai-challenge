"""
Task 3: Semantic Image Retrieval System
Step 1: Extract embeddings using a pretrained vision model
Step 2: Build a FAISS vector index for fast nearest-neighbor search
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as tvm
from torch.utils.data import DataLoader
from medmnist import PneumoniaMNIST
import faiss
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ── Paths ───────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(__file__)
DATA_DIR    = os.path.join(BASE_DIR, "..", "data", "raw")
INDEX_DIR   = os.path.join(BASE_DIR, "index")
FIGURES_DIR = os.path.join(BASE_DIR, "..", "reports", "figures")
os.makedirs(INDEX_DIR,   exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

CLASS_NAMES = ["Normal", "Pneumonia"]
EMBED_DIM   = 512
UPSCALE     = 64


# ── Embedding Model ─────────────────────────────────────────────────────────────
class MedicalEmbedder(nn.Module):
    """
    Medical image embedder using ResNet-18 backbone.
    
    Model selection justification:
    - ResNet-18 provides strong visual features with minimal compute
    - We remove the final classification head and use the penultimate layer (512-d)
    - For medical images, mid-level CNN features capture texture/structure patterns
      relevant to pneumonia (opacification, consolidation patterns)
    - Alternative: BioViL-T or MedCLIP would be ideal but require large downloads;
      ResNet-18 features are proven effective for medical image retrieval tasks
    - The model is used as a fixed feature extractor (no fine-tuning needed for retrieval)
    """
    def __init__(self, pretrained: bool = True):
        super().__init__()
        backbone = tvm.resnet18(weights=tvm.ResNet18_Weights.DEFAULT if pretrained else None)
        # Remove final FC layer → output is 512-d feature vector
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        self.embed_dim = 512

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)          # [B, 512, 1, 1]
        return feat.view(feat.size(0), -1)  # [B, 512]

    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())


# ── Data Loading ────────────────────────────────────────────────────────────────
def get_all_loaders(upscale=UPSCALE, batch_size=128):
    tf = transforms.Compose([
        transforms.Resize((upscale, upscale)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    kw = dict(download=True, root=DATA_DIR, as_rgb=True)
    train_ds = PneumoniaMNIST(split="train", transform=tf, **kw)
    val_ds   = PneumoniaMNIST(split="val",   transform=tf, **kw)
    test_ds  = PneumoniaMNIST(split="test",  transform=tf, **kw)

    loaders = {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=False, num_workers=0),
        "val"  : DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0),
        "test" : DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0),
    }
    datasets = {"train": train_ds, "val": val_ds, "test": test_ds}
    return loaders, datasets


# ── Embedding Extraction ────────────────────────────────────────────────────────
@torch.no_grad()
def extract_embeddings(model: nn.Module, loader: DataLoader,
                       device: torch.device) -> tuple:
    """Extract embeddings and labels for all images in a loader."""
    model.eval()
    all_embeds, all_labels, all_imgs = [], [], []
    for imgs, labels in tqdm(loader, desc="Extracting embeddings"):
        embeds = model(imgs.to(device)).cpu().numpy()
        all_embeds.append(embeds)
        all_labels.extend(labels.squeeze().numpy().tolist())
        all_imgs.append(imgs.cpu())
    embeddings = np.vstack(all_embeds).astype(np.float32)
    labels     = np.array(all_labels, dtype=np.int32)
    images     = torch.cat(all_imgs, dim=0)
    return embeddings, labels, images


# ── FAISS Index ─────────────────────────────────────────────────────────────────
def build_faiss_index(embeddings: np.ndarray, use_l2: bool = False) -> faiss.Index:
    """
    Build a FAISS flat index for exact nearest-neighbor search.
    
    We use IndexFlatIP (inner product / cosine similarity after L2 normalization)
    rather than L2 distance because:
    - Cosine similarity is more robust to magnitude differences in embeddings
    - Better captures semantic similarity for medical image retrieval
    """
    dim = embeddings.shape[1]
    if use_l2:
        index = faiss.IndexFlatL2(dim)
        index.add(embeddings)
    else:
        # Normalize for cosine similarity
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normed = embeddings / (norms + 1e-8)
        index = faiss.IndexFlatIP(dim)
        index.add(normed)
    print(f"  FAISS index built: {index.ntotal} vectors, dim={dim}")
    return index


def save_index(index, embeddings, labels, images, split="test"):
    """Save FAISS index and associated metadata."""
    faiss.write_index(index, os.path.join(INDEX_DIR, f"{split}_index.faiss"))
    np.save(os.path.join(INDEX_DIR, f"{split}_embeddings.npy"), embeddings)
    np.save(os.path.join(INDEX_DIR, f"{split}_labels.npy"),     labels)
    torch.save(images, os.path.join(INDEX_DIR, f"{split}_images.pt"))
    print(f"  Saved index + metadata for split='{split}'")


def load_index(split="test"):
    """Load FAISS index and metadata."""
    index      = faiss.read_index(os.path.join(INDEX_DIR, f"{split}_index.faiss"))
    embeddings = np.load(os.path.join(INDEX_DIR, f"{split}_embeddings.npy"))
    labels     = np.load(os.path.join(INDEX_DIR, f"{split}_labels.npy"))
    images     = torch.load(os.path.join(INDEX_DIR, f"{split}_images.pt"))
    return index, embeddings, labels, images


# ── Precision@k Evaluation ──────────────────────────────────────────────────────
def precision_at_k(index, embeddings, labels, k=5, normalize=True):
    """
    Compute Precision@k for the retrieval system.
    For each query, retrieve top-k results and measure fraction with same label.
    """
    if normalize:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        query_embeds = embeddings / (norms + 1e-8)
    else:
        query_embeds = embeddings

    # Search: returns (distances, indices) for top k+1 (includes self)
    D, I = index.search(query_embeds, k + 1)

    precisions = []
    for i in range(len(labels)):
        # Exclude self (index i)
        retrieved = [I[i][j] for j in range(k + 1) if I[i][j] != i][:k]
        if len(retrieved) == 0:
            continue
        correct = sum(1 for r in retrieved if labels[r] == labels[i])
        precisions.append(correct / len(retrieved))

    return np.mean(precisions), np.array(precisions)


def evaluate_retrieval(index, embeddings, labels, ks=[1, 3, 5, 10]):
    """Evaluate Precision@k for multiple k values."""
    print("\n  Retrieval Evaluation (Precision@k):")
    print("  " + "-"*35)
    results = {}
    for k in ks:
        mean_p, _ = precision_at_k(index, embeddings, labels, k=k)
        results[f"P@{k}"] = float(mean_p)
        print(f"  Precision@{k:2d} : {mean_p:.4f} ({mean_p*100:.1f}%)")
    print("  " + "-"*35)

    # Per-class breakdown
    for cls_id, cls_name in enumerate(CLASS_NAMES):
        cls_mask = labels == cls_id
        cls_embeds = embeddings[cls_mask]
        cls_labels = labels[cls_mask]
        # Build temp index for class-specific queries
        norms = np.linalg.norm(cls_embeds, axis=1, keepdims=True)
        normed = cls_embeds / (norms + 1e-8)
        D, I = index.search(normed, 6)
        all_labels_arr = labels
        precs = []
        orig_indices = np.where(cls_mask)[0]
        for qi, orig_i in enumerate(orig_indices):
            retrieved_orig = []
            for j in range(6):
                if I[qi][j] != orig_i:
                    retrieved_orig.append(I[qi][j])
                if len(retrieved_orig) == 5:
                    break
            correct = sum(1 for r in retrieved_orig if all_labels_arr[r] == cls_id)
            precs.append(correct / max(len(retrieved_orig), 1))
        print(f"  {cls_name:10s} P@5: {np.mean(precs):.4f}")

    return results


# ── Visualization ───────────────────────────────────────────────────────────────
def visualize_retrieval(index, embeddings, labels, images, n_queries=6,
                        k=5, save_path=None):
    """Visualize query image alongside top-k retrieved results."""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normed = embeddings / (norms + 1e-8)

    # Select diverse queries: mix of classes
    normal_idx   = np.where(labels == 0)[0][:3]
    pneum_idx    = np.where(labels == 1)[0][:3]
    query_indices = np.concatenate([normal_idx, pneum_idx])

    fig, axes = plt.subplots(n_queries, k + 2, figsize=((k + 2) * 2.5, n_queries * 2.8))
    fig.suptitle(f"Image-to-Image Retrieval — Top-{k} Results\n"
                 f"(Green border = same class, Red = different class)",
                 fontsize=13, fontweight="bold")

    def show_img(ax, img_tensor, label, border_color=None, title=""):
        img = img_tensor.numpy().transpose(1, 2, 0)
        img = (img * 0.5 + 0.5).clip(0, 1)
        ax.imshow(img[:, :, 0], cmap="gray")
        ax.set_title(title, fontsize=7)
        ax.axis("off")
        if border_color:
            for spine in ax.spines.values():
                spine.set_edgecolor(border_color)
                spine.set_linewidth(3)
                spine.set_visible(True)

    for row, qi in enumerate(query_indices):
        query_embed = normed[qi:qi+1]
        D, I = index.search(query_embed, k + 2)
        retrieved = [I[0][j] for j in range(k + 2) if I[0][j] != qi][:k]

        # Query image
        show_img(axes[row][0], images[qi], labels[qi],
                 border_color="blue",
                 title=f"QUERY\n{CLASS_NAMES[labels[qi]]}")

        # Separator column
        axes[row][1].axis("off")
        axes[row][1].text(0.5, 0.5, "→", ha="center", va="center",
                          fontsize=18, transform=axes[row][1].transAxes)

        # Retrieved images
        for col, ri in enumerate(retrieved):
            same_class = labels[ri] == labels[qi]
            border = "green" if same_class else "red"
            sim_score = float(D[0][col + 1]) if col + 1 < len(D[0]) else 0.0
            show_img(axes[row][col + 2], images[ri], labels[ri],
                     border_color=border,
                     title=f"{CLASS_NAMES[labels[ri]]}\nsim={sim_score:.3f}")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  → Retrieval visualization: {save_path}")
    plt.close()


def visualize_precision_at_k(results, save_path=None):
    """Bar chart of Precision@k results."""
    ks     = list(results.keys())
    values = list(results.values())
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(ks, values, color=colors[:len(ks)], edgecolor="white", lw=1.2)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Retrieval Precision@k — Test Set", fontsize=14, fontweight="bold")
    ax.axhline(0.9, color="gray", ls="--", alpha=0.5, label="0.90 reference")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{val:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  → Precision@k chart: {save_path}")
    plt.close()


def visualize_embedding_space(embeddings, labels, save_path=None):
    """2D PCA visualization of the embedding space."""
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2, random_state=42)
    # Use subset for speed
    n = min(500, len(embeddings))
    idx = np.random.choice(len(embeddings), n, replace=False)
    emb_2d = pca.fit_transform(embeddings[idx])
    lbl_sub = labels[idx]

    fig, ax = plt.subplots(figsize=(8, 7))
    colors = ["#4C72B0", "#DD8452"]
    for cls_id, cls_name in enumerate(CLASS_NAMES):
        mask = lbl_sub == cls_id
        ax.scatter(emb_2d[mask, 0], emb_2d[mask, 1],
                   c=colors[cls_id], label=cls_name, alpha=0.6, s=20)
    ax.set_title("Embedding Space (PCA 2D) — Test Set", fontsize=14, fontweight="bold")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  → Embedding space PCA: {save_path}")
    plt.close()


# ── Main ────────────────────────────────────────────────────────────────────────
def main():
    device = torch.device("cpu")
    print(f"\n{'='*60}")
    print(f"  Task 3: Semantic Image Retrieval System")
    print(f"{'='*60}\n")

    # Load embedding model
    print("Loading embedding model (ResNet-18)...")
    embedder = MedicalEmbedder(pretrained=True).to(device)
    embedder.eval()
    print(f"  Parameters: {embedder.get_num_params():,}")
    print(f"  Embedding dim: {embedder.embed_dim}")

    # Load data
    print("\nLoading datasets...")
    loaders, datasets = get_all_loaders()

    # Extract embeddings for all splits
    all_embeddings, all_labels, all_images = {}, {}, {}
    for split in ["train", "val", "test"]:
        print(f"\nExtracting embeddings for {split} split...")
        emb, lbl, imgs = extract_embeddings(embedder, loaders[split], device)
        all_embeddings[split] = emb
        all_labels[split]     = lbl
        all_images[split]     = imgs
        print(f"  Shape: {emb.shape} | Labels: {np.bincount(lbl)}")

    # Build index on test set (primary evaluation)
    print("\nBuilding FAISS index (test set)...")
    test_index = build_faiss_index(all_embeddings["test"])
    save_index(test_index, all_embeddings["test"],
               all_labels["test"], all_images["test"], split="test")

    # Build full index (train+val+test) for production use
    print("\nBuilding full FAISS index (all splits)...")
    full_embeds = np.vstack([all_embeddings["train"],
                             all_embeddings["val"],
                             all_embeddings["test"]])
    full_labels = np.concatenate([all_labels["train"],
                                  all_labels["val"],
                                  all_labels["test"]])
    full_images = torch.cat([all_images["train"],
                             all_images["val"],
                             all_images["test"]], dim=0)
    full_index = build_faiss_index(full_embeds)
    save_index(full_index, full_embeds, full_labels, full_images, split="full")

    # Save metadata
    meta = {
        "embed_dim"   : int(embedder.embed_dim),
        "model"       : "ResNet-18 (pretrained ImageNet)",
        "similarity"  : "cosine (L2-normalized inner product)",
        "index_type"  : "FAISS IndexFlatIP",
        "splits"      : {s: int(len(all_labels[s])) for s in ["train","val","test"]},
        "full_size"   : int(len(full_labels)),
    }
    with open(os.path.join(INDEX_DIR, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # ── Evaluation ──────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Retrieval Evaluation")
    print(f"{'='*60}")
    results = evaluate_retrieval(test_index, all_embeddings["test"],
                                 all_labels["test"], ks=[1, 3, 5, 10])

    with open(os.path.join(INDEX_DIR, "retrieval_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    # ── Visualizations ───────────────────────────────────────────────────────────
    print("\nGenerating visualizations...")
    visualize_retrieval(
        test_index, all_embeddings["test"],
        all_labels["test"], all_images["test"],
        n_queries=6, k=5,
        save_path=os.path.join(FIGURES_DIR, "retrieval_results.png")
    )
    visualize_precision_at_k(
        results,
        save_path=os.path.join(FIGURES_DIR, "precision_at_k.png")
    )
    visualize_embedding_space(
        all_embeddings["test"], all_labels["test"],
        save_path=os.path.join(FIGURES_DIR, "embedding_space_pca.png")
    )

    print(f"\n{'='*60}")
    print(f"  RETRIEVAL RESULTS SUMMARY")
    print(f"{'='*60}")
    for k, v in results.items():
        print(f"  {k:6s}: {v:.4f} ({v*100:.1f}%)")
    print(f"{'='*60}")
    print("\nTASK3_COMPLETE")
    return results


if __name__ == "__main__":
    main()