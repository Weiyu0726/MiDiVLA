"""Load raw research weights and checkpoints with an embedded model configuration."""

import hashlib
import json
from pathlib import Path

import torch

from .latent_action_quantization_multiscale import LatentActionQuantizationMultiScale


DEFAULT_MODEL_CONFIG = dict(
    dim=1024, quant_dim=8, codebook_size=128, image_size=256, patch_size=32,
    spatial_depth=8, temporal_depth=8, dim_head=64, heads=16, code_seq_len=5,
    v_patch_nums=(3, 4, 5), quant_resi=0.5, share_quant_resi=4,
    using_znorm=True, beta=0.25,
)


def resolve_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select --device cpu.")
    return device


def load_tokenizer(path, device="cpu", config_path=None, overrides=None):
    """Load all weights strictly. External settings must agree with any embedded settings."""
    checkpoint = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a PyTorch state dictionary or a checkpoint containing one")
    embedded = checkpoint.get("model_config", {})
    config = {**DEFAULT_MODEL_CONFIG, **embedded}
    degeneration = checkpoint.get("degeneration_config", {})
    explicit = {}
    if config_path is not None:
        supplied = json.loads(Path(config_path).expanduser().read_text(encoding="utf-8"))
        requested_degeneration = supplied.pop("degeneration_config", {})
        if degeneration and requested_degeneration and requested_degeneration != degeneration:
            raise ValueError("Explicit degeneration_config conflicts with checkpoint metadata")
        degeneration = requested_degeneration or degeneration
        explicit.update(supplied.get("model_config", supplied))
    explicit.update(overrides or {})
    for key, value in explicit.items():
        if key in embedded and json.dumps(value) != json.dumps(embedded[key]):
            raise ValueError(f"Explicit {key}={value!r} conflicts with checkpoint {embedded[key]!r}")
    config.update(explicit)
    state = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))
    state = {key.removeprefix("module."): value for key, value in state.items()}
    model = LatentActionQuantizationMultiScale(**config)
    if degeneration:
        if set(degeneration) != {"scale_index", "noise_ratio"}:
            raise ValueError("degeneration_config needs scale_index and noise_ratio")
        scale_index = degeneration["scale_index"]
        ratio = degeneration["noise_ratio"]
        if type(scale_index) is not int or not 0 <= scale_index < len(model.vq.v_patch_nums):
            raise ValueError("Degeneration scale_index must identify a configured scale (zero-based)")
        if type(ratio) not in (int, float) or not 0 <= ratio <= 1:
            raise ValueError("Degeneration noise_ratio must be between 0 and 1")
        model.vq.degeneration_scale_index = scale_index
        model.vq.degeneration_noise_ratio = ratio
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), config


def sha256sum(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
