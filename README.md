# 🧠 Building Qwen3 from Scratch — A Complete PyTorch Tutorial

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" />
  <img src="https://img.shields.io/badge/HuggingFace-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" />
  <img src="https://img.shields.io/badge/CUDA-76B900?style=for-the-badge&logo=nvidia&logoColor=white" />
</p>

<p align="center">
  A hands-on, end-to-end implementation of a <strong>Qwen3-style language model</strong> built entirely from scratch in PyTorch —  
  featuring modern architecture innovations including GQA, RoPE, SwiGLU, QK-Norm, and the cutting-edge <strong>Muon optimizer</strong>.
</p>

---

## 📖 Overview

This project walks you through building a production-quality transformer language model from the ground up, mirroring the architectural design choices of Alibaba's **Qwen3** model family. Rather than fine-tuning a pretrained model, every component — from the attention mechanism to the optimizer — is implemented and explained from first principles.

The model is trained on the **SmolLM Corpus (cosmopedia-v2)** using a hybrid **Muon + AdamW** optimizer strategy and reaches a final validation perplexity of **3.05** in under 13 minutes on a single T4 GPU.

---

## ✨ Key Features & What You'll Learn

| Feature | Description |
|---|---|
| 🧠 **Grouped-Query Attention (GQA)** | Fewer KV heads than Q heads — reduces memory footprint while keeping quality |
| 💡 **Rotary Positional Embeddings (RoPE)** | Position-aware attention that extrapolates to longer sequences |
| 📐 **QK-Norm (RMSNorm on Q & K)** | Qwen3-style normalization that stabilizes attention scores |
| 🔄 **SwiGLU Feed-Forward Network** | `output = SiLU(gate(x)) × value(x)` — more expressive than standard ReLU FFNs |
| 🚀 **Muon Optimizer** | Newton-Schulz orthogonalization of gradients for 30–50% faster training |
| 🔁 **Hybrid Muon + AdamW** | Muon for 2D weight matrices; AdamW for embeddings and norms |
| 🧵 **Gradient Accumulation + AMP** | Train with larger effective batch sizes using mixed precision |
| 🎛️ **Cosine LR Schedule + Warmup** | Smooth learning rate decay for stable convergence |
| 🧪 **Val Loss / Accuracy / Perplexity** | Comprehensive evaluation metrics logged during training |
| 💾 **Data Caching** | Tokenized dataset caching with `pickle` to skip re-processing |
| 🔮 **Text Generation** | Temperature, Top-k, and Top-p (nucleus) sampling at inference |

---

## 🏗️ Architecture

The model (`MinimalLLM`) is a decoder-only transformer with the following design:

```
Input Tokens
    │
    ▼
Token Embedding (vocab_size × d_model)  ← weight-tied with lm_head
    │
    ▼
┌─────────────────────────────────────┐
│          Transformer Block × 6      │
│                                     │
│  ┌──────────────────────────────┐   │
│  │   Pre-Norm (RMSNorm)         │   │
│  │   Qwen3 Attention (GQA)      │   │
│  │     ├─ Q projection          │   │
│  │     ├─ K projection          │   │
│  │     ├─ V projection          │   │
│  │     ├─ QK-Norm (RMSNorm)     │   │
│  │     ├─ RoPE                  │   │
│  │     ├─ repeat_kv (GQA)       │   │
│  │     └─ Scaled-Dot-Product    │   │
│  │   + Residual                 │   │
│  └──────────────────────────────┘   │
│  ┌──────────────────────────────┐   │
│  │   Pre-Norm (RMSNorm)         │   │
│  │   SwiGLU FFN                 │   │
│  │     ├─ gate_proj (SiLU)      │   │
│  │     ├─ up_proj               │   │
│  │     └─ down_proj             │   │
│  │   + Residual                 │   │
│  └──────────────────────────────┘   │
└─────────────────────────────────────┘
    │
    ▼
Final RMSNorm
    │
    ▼
LM Head (linear, weight-tied)
    │
    ▼
Next Token Logits
```

### Model Configuration

| Hyperparameter | Value |
|---|---|
| `d_model` | 384 |
| `n_layers` | 6 |
| `n_heads` | 8 |
| `n_kv_heads` | 4 (GQA: 2× repeat ratio) |
| `d_ff` | 1536 |
| `max_seq_len` | 512 |
| `dropout` | 0.1 |
| `rms_norm_eps` | 1e-6 |
| **Total Parameters** | **32,150,976 (~32M)** |

---

## 🚀 The Muon Optimizer

The standout innovation in this tutorial is the **Muon (MomentUm Orthogonalized by Newton-schulz)** optimizer — one of the most exciting new optimizers in the LLM training landscape.

**How it works:**
1. Compute momentum-adjusted gradient (with Nesterov acceleration)
2. Apply **Newton-Schulz iteration** (5 steps) to orthogonalize the gradient matrix
3. Update parameters with an aspect-ratio-adaptive learning rate

```python
# Core Newton-Schulz orthogonalization
@torch.compile
def zeropower_via_newtonschulz5(G, steps=5):
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() / (G.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        X = a*X + (b*A + c*A@A) @ X
    return X
```

**Hybrid Strategy:** Muon optimizes 2D weight matrices (attention projections, FFN weights); AdamW handles embeddings, norms, and biases.

| Optimizer | Parameters | Count |
|---|---|---|
| Muon | Attention & FFN weight matrices | ~13.3M |
| AdamW | Embeddings, norms, biases | ~18.9M |

---

## 📊 Training Results

Training on **500,000 tokens** from the `HuggingFaceTB/smollm-corpus` (cosmopedia-v2) dataset:

| Step | Val Loss | Val Accuracy | Val Perplexity |
|---|---|---|---|
| 500 | 4.9942 | 23.3% | 147.6 |
| 1000 | 3.1844 | 40.8% | 24.2 |
| 1500 | 1.8981 | 60.8% | 6.67 |
| **2000 (Final)** | **1.1146** | **75.1%** | **3.05** |

- ⏱️ **Training time:** ~12.6 minutes on a single NVIDIA Tesla T4 (15.8 GB)
- 🏃 **Throughput:** ~2.8 it/s

---

## 🗂️ Notebook Structure

The notebook is organized into **17 well-commented sections:**

| Section | Topic |
|---|---|
| 1 | Setup and Imports |
| 2 | Utility Functions (seeding, reproducibility) |
| 3 | Model Configuration (dataclass) |
| 4 | GQA Helper (`repeat_kv`) + 10 hands-on exercises |
| 5 | Muon Optimizer (Newton-Schulz implementation) |
| 6 | Data Loading & Caching |
| 7 | Dataset Class (sliding window) |
| 8 | Rotary Positional Embeddings (RoPE) |
| 9 | Grouped-Query Attention (`Qwen3Attention`) |
| 10 | SwiGLU Feed-Forward Network |
| 11 | Transformer Block |
| 12 | Complete Language Model (`MinimalLLM`) |
| 13 | Evaluation Function (loss, accuracy, perplexity) |
| 14 | Optimizer Setup (Muon + AdamW hybrid) |
| 15 | Training Loop (AMP, grad accumulation, LR scheduling) |
| 16 | Main Training Script |
| 17 | Model Loading & Inference (demo + interactive) |

---

## ⚡ Quickstart

### Requirements

```bash
pip install torch transformers datasets tqdm
```

### Run on Google Colab (Recommended)

1. Open `Qwen3_from_scratch.ipynb` in [Google Colab](https://colab.research.google.com/)
2. Set runtime to **GPU (T4 or better)**
3. Run all cells from top to bottom
4. Training completes in ~13 minutes

> **Note:** If Colab asks for a `HF_TOKEN`, you can safely hit **Cancel** — it is not required.

### Run Locally

```bash
git clone <your-repo-url>
cd Build_Qwen3_from_scratch
jupyter notebook Qwen3_from_scratch.ipynb
```

---

## 🔮 Text Generation

After training, the model supports flexible sampling strategies:

```python
generated = generate_text(
    model, tokenizer,
    prompt="The future of artificial intelligence",
    max_length=150,
    temperature=0.8,   # Lower = more focused, Higher = more creative
    top_k=50,          # Sample from top-50 tokens only
    top_p=0.9          # Nucleus sampling: cumulative prob threshold
)
```

**Sample outputs** (32M parameter model, ~13 min training):

> *"The future of artificial intelligence, which deals with different variables. For instance, if a case might sound like the power of data needs to different variables..."*

> *"The best way to learn programming is especially when working with others..."*

---

## 📚 Key Concepts Reference

| Concept | Explanation |
|---|---|
| **GQA** | Groups of query heads share one K/V head — `n_kv_heads=4` serves `n_heads=8` queries |
| **RoPE** | Applies rotation matrices to Q & K based on position; enables length extrapolation |
| **RMSNorm** | Normalizes by RMS instead of mean+std; simpler and often more stable than LayerNorm |
| **QK-Norm** | Applies RMSNorm to Q and K *before* computing attention scores |
| **SwiGLU** | `SiLU(gate_proj(x)) * up_proj(x)` gated through `down_proj` |
| **Weight Tying** | `lm_head.weight = token_embedding.weight` — halves embedding parameter count |
| **AMP** | Automatic Mixed Precision: float16 forward pass, float32 gradient accumulation |

---

## 📂 Files

```
Build_Qwen3_from_scratch/
├── Qwen3_from_scratch.ipynb    # Main tutorial notebook (all code + explanations)
├── README.md                   # This file
└── data_cache/                 # Auto-generated: cached tokenized dataset (after first run)
    └── tokenized_data_*.pkl
```

Trained model checkpoints (`best_model.pt`, `final_model.pt`) are saved locally after training runs.

---

## 🙏 Acknowledgements

- **Qwen3** architecture by [Alibaba Cloud](https://huggingface.co/Qwen) — the architectural inspiration for this tutorial
- **Muon optimizer** — based on the Newton-Schulz orthogonalization approach for gradient updates
- **SmolLM Corpus** by [HuggingFace TB](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) — training dataset
- **SmolLM-135M tokenizer** by [HuggingFace TB](https://huggingface.co/HuggingFaceTB/SmolLM-135M) — used for tokenization

---

## 📄 License

This project is released for educational purposes. Feel free to use, modify, and share with attribution.

---

<p align="center">
  Built with ❤️ for those who believe in understanding AI from the ground up.
</p>
