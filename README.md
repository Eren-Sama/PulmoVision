# 🫁 PulmoVision: Vision Transformer with LoRA & Explainable AI for Pneumonia Detection

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-2.11%2Bcu128-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/PEFT-LoRA_r%3D16-blueviolet?style=for-the-badge&logo=huggingface&logoColor=white" alt="PEFT LoRA" />
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/CUDA-12.8_RTX_3050-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="NVIDIA CUDA" />
</p>

---

## 📌 Project Overview

**PulmoVision** is an end-to-end medical AI framework for diagnosing **Pneumonia** from pediatric chest X-rays. Built around a **Vision Transformer (ViT)** architecture, PulmoVision incorporates state-of-the-art **Parameter-Efficient Fine-Tuning (LoRA)**, **Attention Rollout** for spatial explainability, and **Monte Carlo (MC) Dropout** for epistemic uncertainty estimation.

It features a dark-themed, interactive **Streamlit Web Application** designed for rapid diagnostic triage and explainable clinical decision support.

---

## ✨ Key Features

| Feature | Technical Implementation | Value |
|---|---|---|
| **🛸 Vision Transformer (ViT)** | 4 Transformer Encoder Layers, 12 Heads, 512×512 Image Resolution, Patch Size 32×32 ($N=256$ patches). | High-capacity global context capture across pulmonary fields. |
| **⚡ Parameter-Efficient Fine-Tuning (LoRA)** | Hugging Face PEFT with rank $r=16$, $\alpha=32$, targeting Query (`q_proj`) and Value (`v_proj`) matrices. | Trains $<5\%$ of model parameters while freezing base weights. |
| **🔍 Explainable AI (Attention Rollout)** | Hook-based layer-wise attention matrix rollout ($0.5\cdot A + 0.5\cdot I$) with per-token row filtering (`dim=-1`). | Isolates anatomical hotspots and suppresses peripheral artifacts. |
| **🎲 Epistemic Uncertainty (MC Dropout)** | Selective activation of MLP Dropout ($p=0.1$) over $N=30$ stochastic forward passes. | Provides variance, std, confidence %, and a real-time prediction distribution histogram. |
| **🖥️ Interactive Streamlit Dashboard** | Multi-column layout with `@st.cache_resource`, live sidebar sliders (`discard_ratio`, `mc_samples`, `head_fusion`). | Seamless interactive web deployment with cached model loading. |

---

## 🛠️ System Architecture

```
                                  ┌──────────────────────────┐
                                  │   Chest X-Ray Input      │
                                  └────────────┬─────────────┘
                                               │
                                  ┌────────────▼─────────────┐
                                  │   Patch Projection       │
                                  │  (512x512 → 256 Patches) │
                                  └────────────┬─────────────┘
                                               │
                                  ┌────────────▼─────────────┐
                                  │ ViT Encoder + LoRA (r=16)│
                                  │ (4 Layers, 12 Heads)     │
                                  └──────┬────────────┬──────┘
                                         │            │
                  ┌──────────────────────┘            └──────────────────────┐
                  │                                                          │
   ┌──────────────▼──────────────┐                            ┌──────────────▼──────────────┐
   │ Monte Carlo (MC) Dropout    │                            │ Layer-wise Attention Rollout│
   │ (N = 30 Stochastic Passes)  │                            │ (Per-token row filtering)   │
   └──────────────┬──────────────┘                            └──────────────┬──────────────┘
                  │                                                          │
   ┌──────────────▼──────────────┐                            ┌──────────────▼──────────────┐
   │ Diagnostic Confidence &     │                            │ Anatomical Heatmap Overlay  │
   │ Uncertainty Distribution    │                            │ & Hotspot Localization      │
   └──────────────┬──────────────┘                            └──────────────┬──────────────┘
                  │                                                          │
                  └──────────────────────┐            ┌──────────────────────┘
                                         │            │
                                  ┌──────▼────────────▼──────┐
                                  │ Streamlit Web Dashboard  │
                                  └──────────────────────────┘
```

---

## 📁 Repository Structure

```
PulmoVision/
│
├── app.py                     # Streamlit Web Dashboard (Cached model, dark theme, histogram)
├── model.py                   # Custom VisionTransformer, EncoderStack, SelfAttention, Patcher
├── peft_utils.py              # LoRA config, 2-phase checkpoint loading, weight verification
├── explainability.py          # AttentionRolloutHook, per-row discard math, heatmap overlay
├── train.py                   # CLI Training script with WeightedRandomSampler & checkpoint saving
├── predict.py                 # CLI Inference script with optional MC-Dropout uncertainty flags
├── config.py                  # CLI Configuration manager
├── config.toml                # Global hyperparameters (device, dimensions, model path, LoRA)
├── utils.py                   # Weighted sampler & dataset helper functions
├── requirements.txt           # Environment dependencies
├── README.md                  # Project Documentation
│
├── models/
│   └── vit1.pth               # Trained Vision Transformer model weights (~10.5 MB)
│
└── notebook/
    └── vit-pnemonia-detection-kaggle.ipynb   # Complete training & experimental pipeline
```

---

## 🚀 Quickstart & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/Eren-Sama/PulmoVision.git
cd PulmoVision
```

### 2. Set Up Virtual Environment
```bash
python -m venv .venv
# On Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# On Linux/macOS:
source .venv/bin/activate
```

### 3. Install PyTorch & Dependencies
```bash
# CUDA 12.8 Build (NVIDIA GPU recommended)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# Project requirements
pip install -r requirements.txt
```

---

## 💻 Running the Streamlit Web Application

Launch the interactive web application:

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

### Dashboard Controls:
- **MC Dropout samples:** Adjust sample count (1–100) to refine uncertainty estimation.
- **Attention discard ratio:** Tune slider (0.00–0.95, recommended: `0.50–0.70`) to filter edge/border noise.
- **Attention head fusion:** Toggle between `mean`, `max`, and `min` head combination rules.

---

## 🏋️ Training & Inference

### 1. Train via CLI
Organize your dataset into `dataset/train/` and `dataset/test/` with `normal` and `pneumonia` subfolders:

```bash
python train.py dataset/train --test --test-directory dataset/test
```

### 2. Predict via CLI with Uncertainty Analysis
```bash
python predict.py path/to/xray_folder --mc-dropout --mc-samples 30
```

### 3. Generate Standalone Heatmaps
```bash
python explainability.py path/to/chest_xray.png --output outputs/attention_map.png --discard-ratio 0.50
```

### 4. Run Automated Tests
```bash
pytest -q
```

---

## 📊 Dataset & Model Checkpoints

- **Dataset:** [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/lasaljaywardena/pneumonia-chest-x-ray-dataset) from Kaggle.
- **Imbalance Handling:** Handled via `WeightedRandomSampler` during training to balance the 27% Normal vs. 73% Pneumonia distribution.
- **Checkpoint Location:** The trained checkpoint is saved at `models/vit1.pth`.

---

## 👤 Author

**Eklavya Mohan Agrawal**  
*AI & Data Science Researcher*  
- **GitHub:** [@Eren-Sama](https://github.com/Eren-Sama)

---

## 📜 License

This project is licensed under the [MIT License](LICENSE).
