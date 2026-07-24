from pathlib import Path

import torch


LORA_TARGET_MODULES = ("q_proj", "v_proj")
LORA_MODULES_TO_SAVE = ()
TRAINABLE_HEAD_MODULES = ("dense", "final_layer")


def peft_enabled(config):
    return bool(getattr(config, "use_lora", True))


def require_peft():
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        raise ImportError(
            "LoRA training requires Hugging Face peft. Install project requirements "
            "with `pip install -r requirements.txt` before training or loading LoRA adapters."
        ) from exc
    return LoraConfig, get_peft_model


def create_lora_config(config):
    LoraConfig, _ = require_peft()
    lora_kwargs = {
        "r": int(getattr(config, "lora_rank", 16)),
        "lora_alpha": int(getattr(config, "lora_alpha", 32)),
        "target_modules": list(getattr(config, "lora_target_modules", LORA_TARGET_MODULES)),
        "lora_dropout": float(getattr(config, "lora_dropout", getattr(config, "dropout_rate", 0.1))),
        "bias": "none",
    }
    modules_to_save = list(getattr(config, "lora_modules_to_save", LORA_MODULES_TO_SAVE) or [])
    if modules_to_save:
        lora_kwargs["modules_to_save"] = modules_to_save
    return LoraConfig(**lora_kwargs)


def get_wrapped_base_model(model):
    base_model = getattr(model, "base_model", None)
    wrapped_model = getattr(base_model, "model", None)
    return wrapped_model if wrapped_model is not None else model


def mark_trainable_head(model, config):
    base_model = get_wrapped_base_model(model)
    trainable_modules = getattr(config, "trainable_head_modules", TRAINABLE_HEAD_MODULES)
    for module_name in trainable_modules:
        module = getattr(base_model, module_name, None)
        if module is None:
            continue
        for parameter in module.parameters():
            parameter.requires_grad = True


def apply_lora(model, config, print_trainable=True):
    _, get_peft_model = require_peft()
    lora_model = get_peft_model(model, create_lora_config(config))
    mark_trainable_head(lora_model, config)
    if print_trainable and hasattr(lora_model, "print_trainable_parameters"):
        lora_model.print_trainable_parameters()
    return lora_model


def trainable_parameters(model):
    return (parameter for parameter in model.parameters() if parameter.requires_grad)


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return value
    return checkpoint


def load_checkpoint_file(model_path, device):
    path = Path(model_path)
    if not path.exists():
        return None
    checkpoint = torch.load(path, map_location=device)
    return extract_state_dict(checkpoint)


def state_dict_has_lora(state_dict):
    if not isinstance(state_dict, dict):
        return False
    return any("lora_" in key or "base_model.model" in key for key in state_dict)


def convert_legacy_attention_state_dict(state_dict):
    if not isinstance(state_dict, dict):
        return state_dict

    converted = dict(state_dict)
    for key, value in list(state_dict.items()):
        if key.endswith("attention.in_proj_weight"):
            prefix = key[: -len("in_proj_weight")]
            q_weight, k_weight, v_weight = value.chunk(3, dim=0)
            converted[prefix + "q_proj.weight"] = q_weight
            converted[prefix + "k_proj.weight"] = k_weight
            converted[prefix + "v_proj.weight"] = v_weight
            converted.pop(key, None)
        elif key.endswith("attention.in_proj_bias"):
            prefix = key[: -len("in_proj_bias")]
            q_bias, k_bias, v_bias = value.chunk(3, dim=0)
            converted[prefix + "q_proj.bias"] = q_bias
            converted[prefix + "k_proj.bias"] = k_bias
            converted[prefix + "v_proj.bias"] = v_bias
            converted.pop(key, None)
    return converted


def load_state_dict_flexibly(model, state_dict, strict=False):
    load_result = model.load_state_dict(state_dict, strict=strict)
    missing = getattr(load_result, "missing_keys", [])
    unexpected = getattr(load_result, "unexpected_keys", [])
    return missing, unexpected


def prepare_model_with_lora_if_enabled(
    base_model,
    config,
    model_path=None,
    device="cpu",
    print_trainable=False,
    strict=False,
):
    """
    Load order matters:
      - Legacy / full checkpoint  → load into PLAIN model FIRST, then wrap with LoRA.
        (After wrapping, q_proj.weight moves to q_proj.base_layer.weight — a different
        key. Loading afterwards would silently miss those weights.)
      - LoRA checkpoint           → wrap FIRST so lora_A/lora_B keys exist, then load.
    """
    checkpoint_state = load_checkpoint_file(model_path, device) if model_path else None
    is_lora_ckpt = checkpoint_state is not None and state_dict_has_lora(checkpoint_state)

    # ── Phase 1: legacy / full checkpoint → load into bare model BEFORE wrapping ──
    if checkpoint_state is not None and not is_lora_ckpt:
        checkpoint_state = convert_legacy_attention_state_dict(checkpoint_state)
        missing, unexpected = load_state_dict_flexibly(base_model, checkpoint_state, strict=strict)
        if missing:
            print(f"[peft_utils] WARNING: {len(missing)} keys missing after base-model load: "
                  f"{missing[:5]}{'...' if len(missing) > 5 else ''}")
        if unexpected:
            print(f"[peft_utils] WARNING: {len(unexpected)} unexpected keys ignored: "
                  f"{unexpected[:5]}{'...' if len(unexpected) > 5 else ''}")

    # ── Phase 2: optionally wrap with LoRA ────────────────────────────────────────
    model = base_model
    if peft_enabled(config):
        model = apply_lora(base_model, config, print_trainable=print_trainable)

        # LoRA checkpoint → load AFTER wrapping so lora_A / lora_B keys exist
        if is_lora_ckpt:
            missing, unexpected = load_state_dict_flexibly(model, checkpoint_state, strict=strict)
            if missing:
                print(f"[peft_utils] WARNING: {len(missing)} keys missing after LoRA load: "
                      f"{missing[:5]}{'...' if len(missing) > 5 else ''}")

        # Sanity-check: if a legacy checkpoint was loaded, verify q_proj base weights
        # actually landed in the wrapped model (catches wrapping-induced key-name drift).
        if checkpoint_state is not None and not is_lora_ckpt:
            _verify_base_weights(model, checkpoint_state)

    model.to(device)
    model.eval()
    return model


def _verify_base_weights(lora_model, original_state_dict):
    """Spot-check that legacy base weights survived LoRA wrapping."""
    mismatches = []
    sd = lora_model.state_dict()
    for orig_key, orig_val in original_state_dict.items():
        # q_proj.weight in checkpoint → q_proj.base_layer.weight after wrapping
        wrapped_key = orig_key.replace(".weight", ".base_layer.weight").replace(
            ".bias", ".base_layer.bias"
        )
        if wrapped_key in sd:
            if not torch.allclose(sd[wrapped_key].cpu(), orig_val.cpu(), atol=1e-6):
                mismatches.append(orig_key)
        # also accept the original key name (non-LoRA layers stay the same)
    if mismatches:
        print(
            f"[peft_utils] WARNING: {len(mismatches)} base weight(s) do NOT match the "
            f"checkpoint after LoRA wrapping — the pretrained weights were NOT restored: "
            f"{mismatches[:5]}"
        )
