from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from funcyou.utils import DotDict
from PIL import Image
from torchvision import transforms

from explainability import (compute_attention_rollout, overlay_attention_rollout,
                            resize_rollout_mask)
from model import MLP, VisionTransformer
from peft_utils import prepare_model_with_lora_if_enabled

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PulmoVision · Pneumonia Detector",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Import font */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Hero banner */
.hero {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    border-radius: 16px;
    padding: 2.5rem 2rem;
    margin-bottom: 1.5rem;
    text-align: center;
    box-shadow: 0 8px 32px rgba(0,0,0,0.4);
}
.hero h1 {
    font-size: 2.4rem;
    font-weight: 700;
    color: #ffffff;
    margin: 0 0 0.4rem 0;
    letter-spacing: -0.5px;
}
.hero p {
    font-size: 1rem;
    color: #a0aec0;
    margin: 0;
}
.hero .badge {
    display: inline-block;
    background: rgba(99,102,241,0.25);
    color: #a5b4fc;
    border: 1px solid rgba(99,102,241,0.4);
    border-radius: 999px;
    padding: 0.2rem 0.85rem;
    font-size: 0.78rem;
    font-weight: 500;
    margin-top: 0.8rem;
}

/* Result cards */
.result-positive {
    background: linear-gradient(135deg, #450a0a, #7f1d1d);
    border: 1px solid #dc2626;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    color: #fca5a5;
    font-size: 1.15rem;
    font-weight: 600;
    margin: 0.8rem 0;
}
.result-normal {
    background: linear-gradient(135deg, #052e16, #14532d);
    border: 1px solid #16a34a;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    color: #86efac;
    font-size: 1.15rem;
    font-weight: 600;
    margin: 0.8rem 0;
}

/* Section headers */
.section-title {
    font-size: 1.1rem;
    font-weight: 600;
    color: #e2e8f0;
    border-left: 3px solid #6366f1;
    padding-left: 0.6rem;
    margin: 1.4rem 0 0.8rem 0;
}

/* Upload zone label */
.upload-label {
    font-size: 0.9rem;
    color: #94a3b8;
    margin-bottom: 0.3rem;
}

/* Metric overrides */
[data-testid="metric-container"] {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 0.8rem 1rem;
}

/* Image caption */
.stImage > div > div > p {
    color: #64748b !important;
    font-size: 0.8rem !important;
    text-align: center;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #0f172a;
}
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stSelectbox label {
    color: #94a3b8 !important;
    font-size: 0.85rem !important;
}
</style>
""", unsafe_allow_html=True)


# ── Model loading (cached) ─────────────────────────────────────────────────────
@st.cache_resource
def load_model(model_path: str, device: str):
    """Load model once and reuse across all reruns."""
    config = DotDict.from_toml("config.toml")
    config.device = device
    model = VisionTransformer(config)
    model = prepare_model_with_lora_if_enabled(
        model, config, model_path, device, print_trainable=False,
    )
    return model, config


# ── Inference helpers ──────────────────────────────────────────────────────────
def build_inference_transform(image_size: int):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])


def load_and_preprocess_image(image, transform):
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    return transform(image.convert("RGB"))


def activate_mlp_dropout(model):
    model.eval()
    for module in model.modules():
        if isinstance(module, MLP):
            for child in module.modules():
                if isinstance(child, nn.Dropout):
                    child.train()


def predict_with_uncertainty(image, model, device="cpu", mc_samples=30):
    model.to(device)
    image = image.to(device).unsqueeze(0)
    probabilities = []
    mc_samples = max(1, int(mc_samples))

    model.eval()
    activate_mlp_dropout(model)
    with torch.no_grad():
        for _ in range(mc_samples):
            outputs, _ = model(image)
            probabilities.append(outputs.detach().float().view(-1))

    model.eval()
    probabilities = torch.stack(probabilities, dim=0)
    mean_probability = probabilities.mean(dim=0)
    variance = probabilities.var(dim=0, unbiased=False)
    std = variance.sqrt()
    confidence = torch.abs(mean_probability - 0.5) * 2.0
    # all_probs: flat list of per-sample pneumonia probability (for histogram)
    all_probs = probabilities[:, 0].cpu().numpy().tolist()

    return {
        "probability": float(mean_probability[0].cpu()),
        "variance":    float(variance[0].cpu()),
        "std":         float(std[0].cpu()),
        "confidence":  float(confidence[0].cpu()),
        "prediction":  int(mean_probability[0].item() >= 0.5),
        "all_probs":   all_probs,
    }


# ── Main app ───────────────────────────────────────────────────────────────────
def main():
    # Hero header
    st.markdown("""
    <div class="hero">
        <h1>🫁 PulmoVision</h1>
        <p>Pneumonia detection from chest X-rays using a custom Vision Transformer</p>
        <span class="badge">LoRA · MC Dropout · Attention Rollout</span>
    </div>
    """, unsafe_allow_html=True)

    # ── Sidebar ────────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### ⚙️ Inference Settings")

        mc_samples = st.slider(
            "MC Dropout samples", min_value=1, max_value=100, value=30, step=1,
            help="More samples → more stable uncertainty, but slower.",
        )
        discard_ratio = st.slider(
            "Attention discard ratio", min_value=0.0, max_value=0.95, value=0.5, step=0.05,
            help="Zero out this fraction of the lowest attention weights before rollout. "
                 "Higher values suppress 'sink' patches at image borders (recommended: 0.5–0.7).",
        )
        head_fusion = st.selectbox(
            "Attention head fusion", options=["mean", "max", "min"], index=0,
            help="How to merge multi-head attention maps.",
        )

        st.divider()
        st.markdown("### ℹ️ About PulmoVision")
        st.caption(
            "PulmoVision is an AI-powered diagnostic framework for Pneumonia detection from chest X-rays. "
            "It combines Vision Transformers (ViT) with Parameter-Efficient Fine-Tuning (LoRA), "
            "Attention Rollout explainability, and Monte Carlo Dropout for robust uncertainty estimation."
        )

        st.divider()
        st.markdown("### 👤 Created by")
        st.markdown("**Eklavya Mohan Agrawal**")

    # ── Upload ─────────────────────────────────────────────────────────────────
    st.markdown('<p class="upload-label">Upload a chest X-ray (JPG / PNG)</p>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

    if uploaded_file is None:
        st.info("👆 Upload a chest X-ray image to get started.")
        return

    image = Image.open(uploaded_file).convert("RGB")

    # ── Device & model ─────────────────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config_raw = DotDict.from_toml("config.toml")

    if not Path(config_raw.model_path).exists():
        st.warning(f"⚠️ No checkpoint found at `{config_raw.model_path}`. Using random weights.")

    with st.spinner("Loading model…"):
        model, config = load_model(config_raw.model_path, device)

    transform = build_inference_transform(config.image_size)
    preprocessed = load_and_preprocess_image(image, transform)

    # ── Prediction ─────────────────────────────────────────────────────────────
    with st.spinner(f"Running {mc_samples} MC-Dropout forward passes…"):
        pred = predict_with_uncertainty(preprocessed, model, device, mc_samples=mc_samples)

    st.markdown('<div class="section-title">Diagnosis</div>', unsafe_allow_html=True)

    if pred["prediction"] == 1:
        st.markdown(
            f'<div class="result-positive">🫁 Pneumonia Detected &nbsp;·&nbsp; '
            f'Confidence: {pred["confidence"]:.1%}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="result-normal">✅ Normal &nbsp;·&nbsp; '
            f'Pneumonia not detected &nbsp;·&nbsp; Confidence: {pred["confidence"]:.1%}</div>',
            unsafe_allow_html=True,
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Pneumonia probability", f"{pred['probability']:.1%}")
    m2.metric("Confidence",            f"{pred['confidence']:.1%}")
    m3.metric("MC std (uncertainty)",  f"{pred['std']:.4f}")
    m4.metric("MC variance",           f"{pred['variance']:.6f}")

    # ── Explainability ─────────────────────────────────────────────────────────
    with st.spinner("Computing attention rollout…"):
        rollout, _ = compute_attention_rollout(
            model, preprocessed,
            device=device,
            discard_ratio=discard_ratio,
            head_fusion=head_fusion,
        )
    resized_attn  = resize_rollout_mask(rollout[0], config.image_size)[0]
    resized_image = image.resize((config.image_size, config.image_size))

    attn_overlay = overlay_attention_rollout(resized_image, resized_attn)

    st.markdown('<div class="section-title">Explainability · Attention Rollout</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    col1.image(resized_image, caption="Original X-ray",                      use_container_width=True)
    col2.image(attn_overlay,  caption="Attention Rollout (where ViT looks)", use_container_width=True)

    # Panel 3: MC-Dropout probability distribution — always visible, never blank.
    # (The old "uncertainty × attention" formula crushed the map to near-zero
    # whenever the model was confident, e.g. std=0.001 → scale=0.004.)
    with col3:
        all_probs = np.array(pred["all_probs"])
        fig, ax = plt.subplots(figsize=(4, 3), facecolor="#0e1117")
        ax.set_facecolor("#1e293b")
        color = "#ef4444" if pred["prediction"] == 1 else "#22c55e"
        ax.hist(all_probs, bins=20, range=(0.0, 1.0), color=color, alpha=0.85, edgecolor="none")
        ax.axvline(0.5,  color="#f1f5f9", linestyle="--", linewidth=1.2, label="Decision boundary")
        ax.axvline(pred["probability"], color="#facc15", linestyle="-",
                   linewidth=1.8, label=f"Mean: {pred['probability']:.2%}")
        ax.set_xlabel("Pneumonia probability", color="#94a3b8", fontsize=8)
        ax.set_ylabel(f"Count  (n={mc_samples})",  color="#94a3b8", fontsize=8)
        ax.tick_params(colors="#64748b", labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor("#334155")
        ax.legend(fontsize=7, facecolor="#1e293b", labelcolor="#e2e8f0", framealpha=0.8)
        plt.tight_layout(pad=0.4)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.caption(f"MC Dropout · std={pred['std']:.4f} · var={pred['variance']:.6f}")

    st.caption(
        f"Settings — Head fusion: **{head_fusion}** · "
        f"Discard ratio: **{discard_ratio:.2f}** · "
        f"MC samples: **{mc_samples}** · "
        f"Device: **{device.upper()}**"
    )


if __name__ == "__main__":
    main()
