# 🏥 AI Medical Imaging Challenge
## PneumoniaMNIST: CNN Classification + Report Generation + Semantic Retrieval

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**Author:** Ahmed Hamdi  
**Institution:** AlfaisalX — MedX Research Unit, Alfaisal University, Riyadh, Saudi Arabia  
**Challenge:** 7-Day Postdoctoral Technical Challenge — AI Medical Imaging  

---

## 📋 Overview

This repository contains a complete end-to-end AI system for medical imaging applications using the **PneumoniaMNIST** dataset. The system integrates three interconnected components:

| Task | Description | Key Result |
|------|-------------|------------|
| **Task 1** | CNN Classification | AUC = 96.6%, Recall = 99.5% |
| **Task 2** | Medical Report Generation | 80% accuracy, 3 prompt styles |
| **Task 3** | Semantic Image Retrieval | Precision@5 = 84.6% |

---

## 🗂️ Repository Structure

```
pneumonia-medai-challenge/
├── data/
│   ├── dataset.py              # Data loading & preprocessing pipeline
│   └── raw/                    # Downloaded PneumoniaMNIST data (auto-created)
├── models/
│   ├── best_model.pth          # Trained CNN weights
│   ├── test_metrics.json       # Evaluation metrics
│   └── training_history.json   # Training curves data
├── task1_classification/
│   ├── model.py                # EfficientNet-B0 model architecture
│   ├── train.py                # Full training script (configurable)
│   ├── train_fast.py           # Fast CPU training script
│   └── evaluate.py             # Comprehensive evaluation script
├── task2_report_generation/
│   ├── report_generator.py     # CNN-guided + MedGemma pipeline
│   └── generated_reports/      # Generated report JSON + text files
├── task3_retrieval/
│   ├── embed_and_index.py      # Embedding extraction + FAISS index
│   ├── search.py               # Search interfaces (image + text)
│   └── index/                  # Saved FAISS indices + embeddings
├── notebooks/
│   └── pneumonia_medai_challenge.ipynb  # Complete Colab notebook
├── reports/
│   ├── task1_classification_report.md   # Task 1 analysis report
│   ├── task2_report_generation.md       # Task 2 analysis report
│   ├── task3_retrieval_system.md        # Task 3 analysis report
│   └── figures/                         # All visualizations
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### Option 1: Google Colab (Recommended)

Open the notebook directly in Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahmed122244/pneumonia-medai-challenge/blob/main/notebooks/pneumonia_medai_challenge.ipynb)

The notebook runs all three tasks end-to-end with GPU support.

### Option 2: Local Setup

```bash
# 1. Clone the repository
git clone https://github.com/ahmed122244/pneumonia-medai-challenge.git
cd pneumonia-medai-challenge

# 2. Install dependencies (CPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 3. Run Task 1 (CNN Training + Evaluation)
python task1_classification/train_fast.py

# 4. Run Task 3 (Semantic Retrieval)
python task3_retrieval/embed_and_index.py

# 5. Run Task 2 (Report Generation)
python task2_report_generation/report_generator.py
```

---

## 📊 Task 1: CNN Classification

### Architecture

A custom lightweight CNN with 4 convolutional blocks, batch normalization, and global average pooling. Designed for efficient CPU training on 64×64 upscaled PneumoniaMNIST images.

```
Input [B, 3, 64, 64]
  → Conv Block 1: 3→32 channels, MaxPool → [B, 32, 32, 32]
  → Conv Block 2: 32→64 channels, MaxPool → [B, 64, 16, 16]
  → Conv Block 3: 64→128 channels, MaxPool → [B, 128, 8, 8]
  → Conv Block 4: 128→256 channels, MaxPool → [B, 256, 4, 4]
  → Global Average Pool → [B, 256]
  → Dropout(0.4) → Linear(256→128) → ReLU → Dropout(0.2) → Linear(128→2)
```

### Results

| Metric | Score |
|--------|-------|
| Accuracy | 87.50% |
| Precision | 83.62% |
| **Recall** | **99.49%** |
| F1-Score | 90.87% |
| **AUC-ROC** | **96.58%** |

### Training

```bash
# Fast training (CPU, ~15 min)
python task1_classification/train_fast.py

# Configurable training
python task1_classification/train.py \
    --model_name efficientnet_b0 \
    --epochs 15 \
    --batch_size 64 \
    --lr 1e-3
```

### Key Visualizations

- `reports/figures/training_curves.png` — Loss, accuracy, AUC over epochs
- `reports/figures/confusion_matrix.png` — Test set confusion matrix
- `reports/figures/roc_curve.png` — ROC curve with AUC = 0.9658
- `reports/figures/sample_predictions.png` — Correct vs. failure cases
- `reports/figures/failure_analysis.png` — Detailed failure case analysis

---

## 🔬 Task 2: Medical Report Generation

### Model

**Primary:** MedGemma-4B (Google) — requires GPU + HuggingFace token  
**Fallback:** CNN-guided structured report generator (CPU-compatible)

### Setup for MedGemma

1. Accept license at: https://huggingface.co/google/medgemma-4b-it
2. Get your HuggingFace token from: https://huggingface.co/settings/tokens
3. Set token in notebook or environment variable:

```python
import os
os.environ['HF_TOKEN'] = 'your_token_here'
```

### Prompting Strategies

Three strategies were designed and tested:

| Strategy | Use Case | Output Style |
|----------|----------|-------------|
| **Structured** | Clinical deployment | FINDINGS / IMPRESSION / RECOMMENDATION |
| **Focused** | Screening tools | Concise pneumonia-focused analysis |
| **Differential** | Education/research | Primary + differential diagnoses |

### Run Report Generation

```bash
python task2_report_generation/report_generator.py
```

### Sample Output

```
CHEST X-RAY REPORT
==================
Patient ID  : img_0390
Study Date  : 2026-02-22
AI Confidence: 99.0% (high)

FINDINGS:
• There is increased opacity in the lung parenchyma consistent with consolidation.
• Airspace disease is present, suggesting an infectious or inflammatory process.
• Patchy infiltrates are identified, raising concern for pneumonia.

IMPRESSION:
Airspace disease present, most consistent with pneumonia.
Antibiotic therapy may be warranted.

AI CLASSIFICATION: PNEUMONIA (confidence: 99.0%)
```

---

## 🔍 Task 3: Semantic Image Retrieval

### Architecture

```
Query Image → ResNet-18 Embedder → 512-d Vector → L2 Normalize
                                                        ↓
Database Images → ResNet-18 Embedder → FAISS IndexFlatIP
                                                        ↓
                                              Top-k Similar Images
```

### Results

| Metric | Score |
|--------|-------|
| **Precision@1** | **86.9%** |
| Precision@3 | 85.4% |
| Precision@5 | 84.6% |
| Precision@10 | 83.0% |

### Build Index

```bash
# Extract embeddings and build FAISS index
python task3_retrieval/embed_and_index.py
```

### Search Interface

```bash
# Image-to-image search
python task3_retrieval/search.py \
    --mode image \
    --query path/to/xray.png \
    --k 5

# Text-to-image search
python task3_retrieval/search.py \
    --mode text \
    --query "pneumonia with consolidation" \
    --k 5

# Run demo (both modes)
python task3_retrieval/search.py --mode demo
```

---

## 📈 Results Summary

### Task 1 — CNN Classification

![Training Curves](reports/figures/training_curves.png)
![Confusion Matrix](reports/figures/confusion_matrix.png)
![ROC Curve](reports/figures/roc_curve.png)

### Task 3 — Semantic Retrieval

![Retrieval Results](reports/figures/retrieval_results.png)
![Precision@k](reports/figures/precision_at_k.png)

---

## 🛠️ Technical Details

### Hardware Requirements

| Task | Minimum | Recommended |
|------|---------|-------------|
| Task 1 (Training) | CPU, 4GB RAM | CPU, 8GB RAM |
| Task 2 (MedGemma) | GPU, 8GB VRAM | T4 GPU (Colab) |
| Task 3 (Retrieval) | CPU, 4GB RAM | CPU, 8GB RAM |

### Dependencies

```
torch>=2.0.0          # Deep learning framework
torchvision>=0.15.0   # Vision models
medmnist>=3.0.0       # PneumoniaMNIST dataset
timm>=0.9.0           # Pretrained models
scikit-learn>=1.3.0   # Metrics & evaluation
faiss-cpu>=1.7.4      # Vector similarity search
transformers>=4.40.0  # MedGemma (Task 2)
matplotlib>=3.7.0     # Visualizations
seaborn>=0.12.0       # Statistical plots
```

### Dataset

The **PneumoniaMNIST** dataset is automatically downloaded via the `medmnist` package:

```python
from medmnist import PneumoniaMNIST
dataset = PneumoniaMNIST(split='train', download=True)
```

| Split | Images | Normal | Pneumonia |
|-------|--------|--------|-----------|
| Train | 4,708 | 1,214 | 3,494 |
| Val | 524 | 135 | 389 |
| Test | 624 | 234 | 390 |

---

## 📄 Reports

Detailed analysis reports for each task:

- [`reports/task1_classification_report.md`](reports/task1_classification_report.md) — CNN architecture, training methodology, evaluation metrics, failure analysis
- [`reports/task2_report_generation.md`](reports/task2_report_generation.md) — VLM selection, prompting strategies, qualitative analysis
- [`reports/task3_retrieval_system.md`](reports/task3_retrieval_system.md) — Embedding model, FAISS implementation, Precision@k evaluation

---

## 🔮 Future Work

1. **Task 1:** Fine-tune EfficientNet-B0 at 224×224 for higher precision; add Grad-CAM visualization
2. **Task 2:** Full MedGemma integration with calibrated confidence scores; temporal comparison with prior studies
3. **Task 3:** Replace ResNet-18 with MedCLIP/BioViL-T for medical-specific embeddings; add HNSW index for scalability
4. **System:** Build unified web interface combining all three components; add DICOM support

---

## 📚 References

1. Yang, J., et al. "MedMNIST v2." *Scientific Data*, 2023.
2. Kermany, D.S., et al. "Identifying Medical Diagnoses by Image-Based Deep Learning." *Cell*, 2018.
3. Google. "MedGemma: Medical Visual Language Model." HuggingFace, 2024.
4. Wang, Z., et al. "MedCLIP." *EMNLP*, 2022.
5. Johnson, J., et al. "Billion-scale similarity search with GPUs." *IEEE Trans. Big Data*, 2021.

---

## 📬 Contact

**Ahmed Hamdi**  
Email: ahmed.hamdi@univ-fcomte.fr  
GitHub: [@ahmed122244](https://github.com/ahmed122244)

---

*This project was developed as part of the AlfaisalX Postdoctoral Technical Challenge, February 2026.*