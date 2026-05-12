<p align="center">
  <img src="assets/effitorag_banner.png" alt="EffiToRag Banner" width="100%"/>
</p>

<h1 align="center">🌿 EffiToRag</h1>

<h3 align="center">
  <em>Perception-to-Prescription: An End-to-End Intelligent Decision Support System for Plant Disease Diagnosis and Treatment</em>
</h3>

<p align="center">
  <img src="https://img.shields.io/badge/Accuracy-99.13%25-brightgreen?style=for-the-badge&logo=checkmarx&logoColor=white" alt="Accuracy"/>
  <img src="https://img.shields.io/badge/Macro%20F1-0.9889-blue?style=for-the-badge&logo=target&logoColor=white" alt="F1 Score"/>
  <img src="https://img.shields.io/badge/Inference-4.39ms-orange?style=for-the-badge&logo=zap&logoColor=white" alt="Inference"/>
  <img src="https://img.shields.io/badge/Classes-60-purple?style=for-the-badge&logo=seedling&logoColor=white" alt="Classes"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/EfficientNetV2-Backbone-00C853?style=flat-square&logo=tensorflow&logoColor=white"/>
  <img src="https://img.shields.io/badge/Qwen3.5--9B-LLM-FF6F00?style=flat-square&logo=openai&logoColor=white"/>
  <img src="https://img.shields.io/badge/Gradio-Interface-F97316?style=flat-square&logo=gradio&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-Private-red?style=flat-square"/>
</p>

---

## 📌 Overview

**EffiToRag** is a hybrid, end-to-end decision support system that bridges the gap between *visual disease classification* and *actionable agronomic guidance*. Unlike standalone deep learning classifiers that output static labels or general-purpose LLMs prone to hallucination in technical agricultural domains, EffiToRag couples a high-resolution **EfficientNetV2** visual perception engine with a **Retrieval-Augmented Generation (RAG)** pipeline orchestrated by the **Qwen3.5-9B** language model.

The system transforms a raw plant image into an expert-level, scientifically grounded diagnostic report — covering disease identification, severity assessment, treatment protocols, and preventive measures — all within a single, coherent workflow.

> **🎯 Core Philosophy:** *"From Pixel to Prescription"* — A deterministic visual diagnosis feeds directly into a hallucination-minimized knowledge retrieval system, ensuring every recommendation is traceable to peer-reviewed agronomic literature.

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        USER INPUT                                   │
│                   📷 Plant Image + 💬 Question                      │
└─────────────────┬───────────────────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────────────────────────┐
│  🔬 VISUAL PERCEPTION LAYER                                        │
│  ┌───────────────────────────────────────────────────────────────┐  │
│  │  EfficientNetV2 Backbone                                     │  │
│  │  • Fused-MBConv blocks for local texture sensitivity         │  │
│  │  • High-resolution input processing                          │  │
│  │  • Progressive training with CATA strategy                   │  │
│  │  • Output: Deterministic disease label + confidence score    │  │
│  └───────────────────────────────────────────────────────────────┘  │
│  ⏱️ 4.39 ms/image | 53.54M params | ~900 MB VRAM                  │
└─────────────────┬───────────────────────────────────────────────────┘
                  │  Disease Label (Primary Index Key)
                  ▼
┌─────────────────────────────────────────────────────────────────────┐
│  🔍 SEMANTIC RETRIEVAL LAYER (RAG)                                  │
│  ┌───────────────────────────────────────────────────────────────┐  │
│  │  Vision-Driven Semantic Retrieval                            │  │
│  │  • Deterministic label → JSON knowledge base lookup          │  │
│  │  • Sentence Transformer (all-MiniLM-L6-v2) intent analysis   │  │
│  │  • Cosine similarity-based field selection                   │  │
│  │  • Nested field access for granular data extraction          │  │
│  └───────────────────────────────────────────────────────────────┘  │
│  📚 60 expert-validated disease profiles (JSON-structured)         │
└─────────────────┬───────────────────────────────────────────────────┘
                  │  Grounded Context
                  ▼
┌─────────────────────────────────────────────────────────────────────┐
│  🧠 LLM ORCHESTRATION LAYER                                        │
│  ┌───────────────────────────────────────────────────────────────┐  │
│  │  Qwen3.5-9B (Constrained Reasoning)                         │  │
│  │  • In-context learning with verified expert data             │  │
│  │  • Multi-turn conversational support                         │  │
│  │  • Hard boundary fallback for out-of-scope queries           │  │
│  │  • Multi-provider support (Gemini, OpenAI, Ollama, Local)    │  │
│  └───────────────────────────────────────────────────────────────┘  │
│  🛡️ Near-zero hallucination via deterministic grounding            │
└─────────────────┬───────────────────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     📋 EXPERT REPORT                                │
│           Diagnosis • Severity • Treatment • Prevention             │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🔬 Technical Highlights

### 1. Visual Perception — EfficientNetV2 Backbone

| Feature | Detail |
|:---|:---|
| **Architecture** | EfficientNetV2 with Fused-MBConv blocks |
| **Training Strategy** | Two-phase Progressive Training |
| **Phase 1** | Base resolution input, backbone warm-up with full CATA augmentation |
| **Phase 2** | High-resolution fine-tuning with Mixup, Cutmix, and advanced scheduling |
| **Custom Head** | Multi-layer classification head with normalization and non-linear activations |
| **Weight Init** | Truncated normal initialization for classifier layers |
| **Optimization** | Adaptive optimization with gradient clipping and Automatic Mixed Precision (AMP) |
| **Dynamic Dropout** | Ratchet mechanism — dropout rate automatically adapts at high validation accuracy thresholds |
| **Regularization** | Label smoothing, weight decay, and annealing scheduler |

### 2. Data Engineering — Class-Aware Tiered Augmentation (CATA)

A custom data pipeline designed to combat long-tail class imbalance while preserving pathological fidelity:

| Tier | Augmentation Strategy | Key Techniques |
|:---|:---|:---|
| **Ultra-Critical** | Aggressive recursive chaining | Elastic deformation, CLAHE, extreme rotation, ISO noise, Cutout |
| **Critical** | Balanced growth | Grid distortion, color jitter, pipeline chaining |
| **Medium** | Single pass standard | Flip, rotation, brightness/contrast adjustment |
| **High** | Preservative only | Minimal geometric transforms to maintain data fidelity |

**Quality Assurance Gate:**
- **pHash Deduplication:** Perceptual Hashing with dynamic distance thresholds to reject near-duplicate augmentations
- **Entropy Filtering:** Grayscale variance and color channel distribution analysis to eliminate low-information or corrupted samples
- **Content-Aware Pipelines:** Separate transformation strategies for healthy tissue (geometry-preserving) vs. diseased tissue (texture-sensitive)

**Result:** Massive raw dataset expansion yielding balanced, high-entropy training samples. Test set remains completely untouched — zero augmentation, zero leakage.

### 3. Semantic Retrieval — Vision-Driven RAG

Unlike conventional RAG systems that rely on ambiguous free-text queries, EffiToRag uses the **visual model's deterministic diagnosis label** as the primary search key:

- **Knowledge Base:** 60 expert-validated disease profiles structured in hierarchical JSON format with nested fields (pathogen lifecycle, treatment protocols, severity assessment, seasonal risk factors)
- **Zero-Shot Extraction:** Knowledge base initially generated via Gemini 3.1 Pro structured extraction, then manually validated by domain experts (Cohen's Kappa κ = 0.89)
- **Semantic Intent Analysis:** User queries are encoded via a lightweight multilingual Sentence Transformer and matched against field descriptions using cosine similarity
- **Field Selector:** Dynamic field routing — only semantically relevant data fields are retrieved and passed to the LLM, minimizing context noise
- **Hallucination Barrier:** LLM responses are strictly constrained to retrieved, verified data. Out-of-scope queries trigger a deterministic fallback response instead of generative speculation

### 4. LLM Orchestration — Constrained Generation

- **Model:** Qwen3.5-9B as the primary reasoning engine
- **Multi-Provider Architecture:** Pluggable backend supporting Gemini, OpenAI, Ollama, and local llama.cpp instances via OpenAI-compatible API
- **Constrained Reasoning:** In-context learning paradigm — the LLM synthesizes RAG-retrieved expert data into actionable advice without relying on its own parametric knowledge
- **Proactive Decision Support:** Severity-aware response generation with step-by-step intervention strategies, yield impact projections, and integrated pest management (IPM) recommendations
- **Multi-Turn Conversation:** Context-preserving dialogue for follow-up questions with a configurable sliding window history
- **Low Confidence Handling:** When detection confidence drops below threshold, the system returns Top-K differential predictions instead of committing to a potentially wrong diagnosis

---

## 📊 Performance

### Internal Benchmark (Held-out Leak-Free Test Set)

| Metric | Phase 1 (Base Res) | Phase 2 (High Res) |
|:---|:---|:---|
| **Accuracy** | 99.05% ± 0.18 | **99.13% ± 0.17** |
| **Macro F1** | 0.9851 ± 0.02 | **0.9889 ± 0.01** |
| **Weighted F1** | 0.9905 | **0.9913** |
| **Top-5 Accuracy** | 99.28% | **99.40%** |
| **Inference** | 1.71 ms/img | 4.39 ms/img |
| **Cohen's Kappa** | — | **0.9910** |

### Comparative Benchmark (Same Dataset, Same Protocol)

| Model | Family | Accuracy | Macro F1 | Inference |
|:---|:---|:---|:---|:---|
| ResNet-50 | Traditional CNN | 96.85% | 0.9610 | 3.25 ms |
| Vision Transformer (ViT) | Transformer | 99.03% | 0.9863 | 9.54 ms |
| Swin Transformer | Hierarchical Transformer | 99.03% | 0.9863 | 7.15 ms |
| **EffiToRag (EfficientNetV2)** | **Modern CNN** | **99.13%** | **0.9889** | **4.39 ms** |

> All models were trained with the same data split, CATA augmentation strategy, and leak-free evaluation protocol.

### Human Expert Evaluation (Blind A/B Test, N=100)

| Criterion | Score (1-5) | Success Rate |
|:---|:---|:---|
| Diagnostic Accuracy | 4.92 | 98.4% |
| Prescription Applicability | 4.85 | 97.0% |
| Safety (Hallucination Absence) | **5.00** | **100.0%** |

---

## ⚙️ Hardware Requirements

| Component | Requirement |
|:---|:---|
| **GPU** | NVIDIA GPU with ≥ 8 GB VRAM (tested on RTX 5080) |
| **VRAM Breakdown** | EfficientNetV2: ~900 MB · Qwen3.5-9B: ~6 GB |
| **CUDA** | 12.x recommended |
| **RAM** | ≥ 16 GB |
| **Disk** | ~15 GB (model weights + dataset) |

---

## 📄 Citation

If you use this work in your research, please cite:

```bibtex
@article{effitorag2026,
  title     = {EffiToRag: An End-to-End Intelligent Decision Support System 
               for Plant Disease Diagnosis Using EfficientNetV2 and 
               Retrieval-Augmented Generation},
  year      = {2026},
  note      = {EfficientNetV2 + Qwen3.5-9B + RAG Architecture},
  keywords  = {EfficientNetV2, RAG, plant disease, precision agriculture, 
               hallucination mitigation, decision support system}
}
```

---

## 📬 Contact

For inquiries, collaborations, or access requests regarding the codebase, please reach out via GitHub Issues or direct message.

---

<p align="center">
  <strong>Built with 🌿 for precision agriculture</strong>
</p>
