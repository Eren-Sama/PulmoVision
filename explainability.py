import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from funcyou.utils import DotDict
from matplotlib import cm, colormaps
from PIL import Image
from torchvision import transforms

from model import SelfAttention, VisionTransformer
from peft_utils import prepare_model_with_lora_if_enabled


class AttentionRolloutHook:
    def __init__(self, model):
        self.attentions = []
        self.handles = []
        for _, module in model.named_modules():
            if isinstance(module, SelfAttention) or module.__class__.__name__ == "SelfAttention":
                self.handles.append(module.register_forward_hook(self._save_attention))

    def _save_attention(self, module, inputs, output):
        if isinstance(output, tuple) and len(output) == 2:
            self.attentions.append(output[1].detach())

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []


def _fuse_attention_heads(attention, head_fusion):
    if attention.dim() == 3:
        return attention
    if head_fusion == "mean":
        return attention.mean(dim=1)
    if head_fusion == "max":
        return attention.max(dim=1).values
    if head_fusion == "min":
        return attention.min(dim=1).values
    raise ValueError("head_fusion must be one of: mean, max, min")


def _discard_low_attention(attention, discard_ratio):
    if discard_ratio <= 0:
        return attention

    attention = attention.clone()
    num_tokens = attention.shape[-1]
    discard_count = int(num_tokens * discard_ratio)
    if discard_count <= 0 or discard_count >= num_tokens:
        return attention

    # Per-token row filtering (along dim=-1): zero out lowest `discard_ratio` fraction per row
    indices = attention.topk(discard_count, dim=-1, largest=False).indices
    attention.scatter_(dim=-1, index=indices, value=0.0)
    return attention


def attention_rollout_from_weights(
    attentions,
    discard_ratio=0.0,
    head_fusion="mean",
    has_class_token=None,
):
    rollout = None

    for attention in attentions:
        attention = _fuse_attention_heads(attention, head_fusion)
        attention = _discard_low_attention(attention, discard_ratio)

        identity = torch.eye(
            attention.shape[-1], device=attention.device, dtype=attention.dtype
        ).unsqueeze(0)
        attention = attention + identity
        attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        rollout = attention if rollout is None else torch.bmm(attention, rollout)

    if rollout is None:
        raise RuntimeError("No attention maps were captured. Check that the model uses SelfAttention layers.")

    token_count = rollout.shape[-1]
    if has_class_token is None:
        has_class_token = int(math.sqrt(token_count - 1)) ** 2 == token_count - 1

    if has_class_token:
        patch_attention = rollout[:, 0, 1:]
    else:
        patch_attention = rollout.mean(dim=1)

    patch_count = patch_attention.shape[-1]
    grid_size = int(math.sqrt(patch_count))
    if grid_size * grid_size != patch_count:
        raise ValueError(f"Cannot reshape {patch_count} patches into a square grid.")

    patch_attention = patch_attention.view(-1, grid_size, grid_size)
    flat = patch_attention.flatten(start_dim=1)
    min_values = flat.min(dim=1).values.view(-1, 1, 1)
    max_values = flat.max(dim=1).values.view(-1, 1, 1)
    return (patch_attention - min_values) / (max_values - min_values).clamp_min(1e-6)


def compute_attention_rollout(
    model,
    image_tensor,
    device="cpu",
    discard_ratio=0.0,
    head_fusion="mean",
    has_class_token=None,
):
    if image_tensor.dim() == 3:
        image_tensor = image_tensor.unsqueeze(0)

    image_tensor = image_tensor.to(device)
    model.to(device)
    model.eval()

    hook = AttentionRolloutHook(model)
    try:
        with torch.inference_mode():
            outputs, _ = model(image_tensor)
    finally:
        hook.close()

    rollout = attention_rollout_from_weights(
        hook.attentions,
        discard_ratio=discard_ratio,
        head_fusion=head_fusion,
        has_class_token=has_class_token,
    )
    return rollout, outputs


def resize_rollout_mask(mask, image_size):
    if mask.dim() == 2:
        mask = mask.unsqueeze(0)
    mask = mask.unsqueeze(1)
    mask = F.interpolate(mask, size=(image_size, image_size), mode="bilinear", align_corners=False)
    return mask.squeeze(1)


def overlay_attention_rollout(image, mask, alpha=0.45, cmap_name="jet"):
    if isinstance(image, Image.Image):
        image_array = np.asarray(image.convert("RGB")).astype(np.float32) / 255.0
    else:
        image_array = image.detach().cpu()
        if image_array.dim() == 4:
            image_array = image_array[0]
        image_array = image_array.permute(1, 2, 0).numpy()
        image_array = np.clip(image_array, 0.0, 1.0)

    mask_array = mask.detach().cpu()
    if mask_array.dim() == 3:
        mask_array = mask_array[0]
    mask_array = mask_array.numpy()

    # Support both legacy and modern matplotlib colormap APIs.
    cmap = cm.get_cmap(cmap_name) if hasattr(cm, "get_cmap") else colormaps.get_cmap(cmap_name)
    heatmap = cmap(mask_array)[..., :3].astype(np.float32)
    overlay = (1.0 - alpha) * image_array + alpha * heatmap
    return Image.fromarray(np.clip(overlay * 255.0, 0, 255).astype(np.uint8))


def build_inference_transform(image_size):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ]
    )


def load_image_tensor(image_path, image_size):
    image = Image.open(image_path).convert("RGB")
    transform = build_inference_transform(image_size)
    return image, transform(image)


def main():
    parser = argparse.ArgumentParser(description="Generate ViT Attention Rollout heatmaps.")
    parser.add_argument("image_path", type=str, help="Path to a chest X-ray image.")
    parser.add_argument("--config", type=str, default="config.toml", help="Path to config.toml.")
    parser.add_argument("--model-path", type=str, default=None, help="Optional checkpoint path.")
    parser.add_argument("--output", type=str, default="attention_rollout.png", help="Output heatmap path.")
    parser.add_argument("--discard-ratio", type=float, default=None, help="Fraction of lowest attentions to drop.")
    args = parser.parse_args()

    config = DotDict.from_toml(args.config)
    config.device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = args.model_path or config.model_path
    discard_ratio = (
        args.discard_ratio
        if args.discard_ratio is not None
        else float(getattr(config, "attention_rollout_discard_ratio", 0.0))
    )

    model = VisionTransformer(config)
    model = prepare_model_with_lora_if_enabled(model, config, model_path, config.device)
    image, image_tensor = load_image_tensor(args.image_path, config.image_size)

    rollout, outputs = compute_attention_rollout(
        model,
        image_tensor,
        device=config.device,
        discard_ratio=discard_ratio,
    )
    resized_mask = resize_rollout_mask(rollout[0], config.image_size)
    overlay = overlay_attention_rollout(image.resize((config.image_size, config.image_size)), resized_mask[0])
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    overlay.save(args.output)

    probability = float(outputs.detach().cpu().view(-1)[0])
    print(f"Saved attention rollout to {args.output}")
    print(f"Pneumonia probability: {probability:.4f}")


if __name__ == "__main__":
    main()
