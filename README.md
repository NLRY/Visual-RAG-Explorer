# Visual-RAG: End-to-End Document Retrieval via Late Interaction

A pure vision-based Retrieval-Augmented Generation (RAG) system specifically designed for complex academic papers (e.g., extracting network architectures and quantitative tables in Concealed Object Detection research). 

Unlike traditional OCR-based RAG pipelines that suffer from layout destruction and text biases, this project treats **Document as Image** and leverages the **ColQwen2** Vision Language Model with a **Late Interaction (MaxSim)** mechanism to achieve fine-grained, patch-level multimodal retrieval.

## 🌟 Highlights & Innovations
* **Zero OCR Dependency:** Bypasses text extraction completely. Natively understands complex charts, formulas, and dense tables (e.g., the SINet-V2 framework pipeline) using Qwen2-VL's Naive Dynamic Resolution.
* **Late Interaction (ColBERT paradigm):** Retains multi-vector embeddings for all image patches, matching user query tokens directly to visual regions instead of a single compressed vector.
* **Edge-Cloud Synergy:**
  * **Edge Retrieval:** Runs ColQwen2-2B locally on a consumer GPU (6GB VRAM) via `bitsandbytes` **NF4 (4-bit) Quantization**.
  * **Cloud Generation:** Integrates with Alibaba's `Qwen-VL-Max` API for deep multimodal reasoning on the retrieved visual context.

## 🚀 Quick Start

### 1. Installation
```bash
conda create -n visual-rag python=3.10
conda activate visual-rag
pip install -r requirements.txt # includes byaldi, dashscope, bitsandbytes
