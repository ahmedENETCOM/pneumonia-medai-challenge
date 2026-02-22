"""
Task 3: Search Interface
Provides image-to-image and text-to-image search capabilities.
Command-line interface for both retrieval modes.
"""

import os
import sys
import argparse
import numpy as np
import torch
import torchvision.transforms as transforms
import faiss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from task3_retrieval.embed_and_index import MedicalEmbedder, load_index, CLASS_NAMES

BASE_DIR  = os.path.dirname(__file__)
INDEX_DIR = os.path.join(BASE_DIR, "index")
OUT_DIR   = os.path.join(BASE_DIR, "..", "reports", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

UPSCALE = 64

# ── Text-to-Image Search ────────────────────────────────────────────────────────
# Simple keyword-based text search (no VLM needed)
# Maps text descriptions to class labels for retrieval
TEXT_LABEL_MAP = {
    # Pneumonia keywords
    "pneumonia"       : 1, "infection"       : 1, "opacity"         : 1,
    "consolidation"   : 1, "infiltrate"      : 1, "abnormal"        : 1,
    "disease"         : 1, "pathology"       : 1, "infected"        : 1,
    "inflammation"    : 1, "bacterial"       : 1, "viral"           : 1,
    # Normal keywords
    "normal"          : 0, "healthy"         : 0, "clear"           : 0,
    "no finding"      : 0, "negative"        : 0, "unremarkable"    : 0,
    "no pneumonia"    : 0, "no infection"    : 0, "no opacity"      : 0,
}


def text_to_label(text: str) -> int:
    """Map a text query to a class label using keyword matching."""
    text_lower = text.lower()
    for keyword, label in TEXT_LABEL_MAP.items():
        if keyword in text_lower:
            return label
    # Default: return -1 (search across all)
    return -1


# ── Image Preprocessing ─────────────────────────────────────────────────────────
def preprocess_image(image_path: str, upscale: int = UPSCALE) -> torch.Tensor:
    """Load and preprocess an image for embedding extraction."""
    tf = transforms.Compose([
        transforms.Resize((upscale, upscale)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    img = Image.open(image_path).convert("RGB")
    return tf(img).unsqueeze(0)  # [1, 3, H, W]


# ── Search Functions ────────────────────────────────────────────────────────────
def image_to_image_search(query_img_tensor: torch.Tensor,
                           embedder: MedicalEmbedder,
                           index: faiss.Index,
                           embeddings: np.ndarray,
                           labels: np.ndarray,
                           images: torch.Tensor,
                           k: int = 5,
                           query_label: int = None) -> dict:
    """
    Image-to-image search: given a query image tensor, retrieve k most similar images.
    
    Args:
        query_img_tensor : preprocessed image tensor [1, 3, H, W]
        embedder         : embedding model
        index            : FAISS index
        embeddings       : all database embeddings
        labels           : all database labels
        images           : all database images
        k                : number of results to return
        query_label      : true label of query (optional, for evaluation)
    
    Returns:
        dict with retrieved indices, labels, similarities, and images
    """
    device = torch.device("cpu")
    embedder.eval()
    with torch.no_grad():
        query_embed = embedder(query_img_tensor.to(device)).cpu().numpy()

    # Normalize for cosine similarity
    norm = np.linalg.norm(query_embed, axis=1, keepdims=True)
    query_normed = query_embed / (norm + 1e-8)

    # Search
    D, I = index.search(query_normed, k + 1)
    retrieved_idx = I[0][:k]
    similarities  = D[0][:k]

    return {
        "query_embed"    : query_embed,
        "retrieved_idx"  : retrieved_idx,
        "retrieved_labels": labels[retrieved_idx],
        "similarities"   : similarities,
        "retrieved_images": images[retrieved_idx],
        "query_label"    : query_label,
    }


def text_to_image_search(text_query: str,
                          index: faiss.Index,
                          embeddings: np.ndarray,
                          labels: np.ndarray,
                          images: torch.Tensor,
                          k: int = 5) -> dict:
    """
    Text-to-image search: given a text description, retrieve relevant images.
    
    Implementation: keyword-based label matching + random sampling from matched class.
    This approach works without a VLM/CLIP model, using medical domain knowledge
    to map text descriptions to visual categories.
    
    For a full CLIP-based implementation, see the Colab notebook which uses
    BioViL-T or PMC-CLIP for true text-image embedding alignment.
    
    Args:
        text_query : natural language description
        index      : FAISS index
        embeddings : all database embeddings
        labels     : all database labels
        images     : all database images
        k          : number of results to return
    
    Returns:
        dict with retrieved results and matched label
    """
    matched_label = text_to_label(text_query)
    print(f"  Text query: '{text_query}'")
    print(f"  Matched label: {CLASS_NAMES[matched_label] if matched_label >= 0 else 'All classes'}")

    if matched_label >= 0:
        # Filter to matched class
        class_mask = labels == matched_label
        class_indices = np.where(class_mask)[0]
        # Use centroid of class embeddings as query
        class_embeds = embeddings[class_mask]
        centroid = class_embeds.mean(axis=0, keepdims=True).astype(np.float32)
        norm = np.linalg.norm(centroid, axis=1, keepdims=True)
        centroid_normed = centroid / (norm + 1e-8)
        D, I = index.search(centroid_normed, k)
        retrieved_idx = I[0]
    else:
        # Return diverse sample across all classes
        retrieved_idx = np.random.choice(len(labels), k, replace=False)
        D = np.ones((1, k))

    return {
        "text_query"      : text_query,
        "matched_label"   : matched_label,
        "retrieved_idx"   : retrieved_idx,
        "retrieved_labels": labels[retrieved_idx],
        "similarities"    : D[0] if len(D[0]) == k else np.ones(k),
        "retrieved_images": images[retrieved_idx],
    }


# ── Visualization ───────────────────────────────────────────────────────────────
def visualize_search_results(query_img, query_label, results: dict,
                              title: str, save_path: str = None):
    """Visualize query + retrieved results."""
    k = len(results["retrieved_idx"])
    fig, axes = plt.subplots(1, k + 2, figsize=((k + 2) * 2.5, 3.5))
    fig.suptitle(title, fontsize=12, fontweight="bold")

    def show(ax, img_tensor, label, border_color=None, caption=""):
        img = img_tensor.numpy().transpose(1, 2, 0)
        img = (img * 0.5 + 0.5).clip(0, 1)
        ax.imshow(img[:, :, 0], cmap="gray")
        ax.set_title(caption, fontsize=8)
        ax.axis("off")
        if border_color:
            for spine in ax.spines.values():
                spine.set_edgecolor(border_color)
                spine.set_linewidth(3)
                spine.set_visible(True)

    # Query
    q_label_str = CLASS_NAMES[query_label] if query_label is not None else "Unknown"
    show(axes[0], query_img.squeeze(0) if query_img.dim() == 4 else query_img,
         query_label, border_color="blue", caption=f"QUERY\n{q_label_str}")

    # Arrow
    axes[1].axis("off")
    axes[1].text(0.5, 0.5, "→", ha="center", va="center",
                 fontsize=20, transform=axes[1].transAxes)

    # Results
    for i, (ri, sim) in enumerate(zip(results["retrieved_idx"],
                                       results["similarities"])):
        r_label = int(results["retrieved_labels"][i])
        same    = (query_label is not None) and (r_label == query_label)
        border  = "green" if same else "red"
        show(axes[i + 2], results["retrieved_images"][i],
             r_label, border_color=border,
             caption=f"{CLASS_NAMES[r_label]}\nsim={sim:.3f}")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  → Saved: {save_path}")
    plt.close()


# ── CLI ─────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Medical Image Retrieval Search")
    parser.add_argument("--mode",    choices=["image", "text", "demo"], default="demo",
                        help="Search mode: image-to-image, text-to-image, or demo")
    parser.add_argument("--query",   type=str, default=None,
                        help="Image path (image mode) or text query (text mode)")
    parser.add_argument("--k",       type=int, default=5,
                        help="Number of results to retrieve")
    parser.add_argument("--split",   type=str, default="test",
                        help="Index split to search in")
    parser.add_argument("--save",    type=str, default=None,
                        help="Path to save visualization")
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"  Medical Image Retrieval — {args.mode.upper()} Search")
    print(f"{'='*60}\n")

    # Load index
    print(f"Loading {args.split} index...")
    index, embeddings, labels, images = load_index(args.split)
    print(f"  Index size: {index.ntotal} vectors")

    # Load embedder
    embedder = MedicalEmbedder(pretrained=True)
    embedder.eval()

    if args.mode == "demo":
        # Run demo: both image-to-image and text-to-image
        print("\n--- Demo Mode: Image-to-Image Search ---")
        # Use first test image as query
        query_img   = images[0:1]
        query_label = int(labels[0])
        results_i2i = image_to_image_search(
            query_img, embedder, index, embeddings, labels, images, k=args.k,
            query_label=query_label
        )
        save_i2i = args.save or os.path.join(OUT_DIR, "demo_image_search.png")
        visualize_search_results(
            query_img, query_label, results_i2i,
            f"Image-to-Image Search (Query: {CLASS_NAMES[query_label]})",
            save_path=save_i2i
        )

        print("\n--- Demo Mode: Text-to-Image Search ---")
        text_queries = [
            "pneumonia with consolidation",
            "normal healthy chest",
            "bacterial infection opacity",
        ]
        for i, tq in enumerate(text_queries):
            results_t2i = text_to_image_search(
                tq, index, embeddings, labels, images, k=args.k
            )
            matched = results_t2i["matched_label"]
            save_t2i = os.path.join(OUT_DIR, f"demo_text_search_{i+1}.png")
            # Use centroid image as proxy query display
            visualize_search_results(
                images[np.where(labels == matched)[0][0]],
                matched, results_t2i,
                f"Text Search: '{tq}'",
                save_path=save_t2i
            )

        print("\n✅ Demo complete! Check reports/figures/ for visualizations.")

    elif args.mode == "image":
        if args.query is None:
            print("Error: --query <image_path> required for image mode")
            return
        query_tensor = preprocess_image(args.query)
        results = image_to_image_search(
            query_tensor, embedder, index, embeddings, labels, images, k=args.k
        )
        save_path = args.save or os.path.join(OUT_DIR, "image_search_result.png")
        visualize_search_results(
            query_tensor, None, results,
            f"Image-to-Image Search (k={args.k})",
            save_path=save_path
        )
        print(f"\nTop-{args.k} results:")
        for i, (ri, sim) in enumerate(zip(results["retrieved_idx"],
                                           results["similarities"])):
            print(f"  {i+1}. Index={ri} | Label={CLASS_NAMES[int(labels[ri])]} | Sim={sim:.4f}")

    elif args.mode == "text":
        if args.query is None:
            print("Error: --query <text> required for text mode")
            return
        results = text_to_image_search(
            args.query, index, embeddings, labels, images, k=args.k
        )
        save_path = args.save or os.path.join(OUT_DIR, "text_search_result.png")
        matched = results["matched_label"]
        visualize_search_results(
            images[np.where(labels == matched)[0][0]],
            matched, results,
            f"Text Search: '{args.query}'",
            save_path=save_path
        )
        print(f"\nTop-{args.k} results for: '{args.query}'")
        for i, ri in enumerate(results["retrieved_idx"]):
            print(f"  {i+1}. Index={ri} | Label={CLASS_NAMES[int(labels[ri])]}")


if __name__ == "__main__":
    main()