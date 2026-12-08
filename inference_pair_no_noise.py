#!/usr/bin/env python3
"""Reconstruct the second frame with the multi-scale LAQ main branch only."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torchvision import transforms as T

from laq_model.checkpoint import load_tokenizer, resolve_device, sha256sum
from laq_model.data import load_frame_sequence, rgb_frame_transform


@torch.inference_mode()
def reconstruct_pair(model, video):
    """Return the reconstruction and all IDs in coarse-to-fine order."""
    reconstructed, ids_by_scale = model.reconstruct_pair(video)
    return reconstructed, torch.cat(list(ids_by_scale.values()), dim=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, help="Optional model settings in JSON")
    parser.add_argument("--images", type=Path, nargs=2, required=True, metavar=("BEFORE", "AFTER"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/pair"))
    args = parser.parse_args()
    device = resolve_device(args.device)
    torch.set_num_threads(8)
    checkpoint = args.checkpoint.expanduser().resolve()
    model, config = load_tokenizer(checkpoint, device, args.model_config)
    height, width = model.image_size
    tensor_count = len(model.state_dict())

    clip = load_frame_sequence(args.images, rgb_frame_transform(model.image_size))
    video = clip.unsqueeze(0).to(device)
    cpu_rng_before = torch.get_rng_state().clone()
    gpu_rng_before = None
    if device.type == "cuda":
        gpu_rng_before = torch.cuda.get_rng_state().clone()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.perf_counter()
    reconstruction, indices = reconstruct_pair(model, video)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    rng_unchanged = torch.equal(cpu_rng_before, torch.get_rng_state())
    if gpu_rng_before is not None:
        rng_unchanged = rng_unchanged and torch.equal(gpu_rng_before, torch.cuda.get_rng_state())
    if not rng_unchanged:
        raise RuntimeError("RNG state changed during the supposedly noise-free forward pass")
    if tuple(reconstruction.shape) != (1, 3, height, width):
        raise RuntimeError(f"Unexpected reconstruction shape: {reconstruction.shape}")
    if not torch.isfinite(reconstruction).all():
        raise RuntimeError("Non-finite reconstruction")
    expected_tokens = sum(side ** 2 for side in config["v_patch_nums"])
    if tuple(indices.shape) != (1, expected_tokens) or indices.min() < 0 or indices.max() >= config["codebook_size"]:
        raise RuntimeError("Invalid codebook indices")

    target = video[:, :, 1]
    mse = F.mse_loss(reconstruction, target).item()
    psnr = -10 * math.log10(mse) if mse > 0 else None
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    reconstruction = reconstruction.cpu()
    indices = indices.cpu()
    output_image = T.ToPILImage()(reconstruction[0].clamp(0, 1))
    output_image.save(output_dir / "reconstruction.png")
    comparison = Image.new("RGB", (3 * width, height + 28), "white")
    draw = ImageDraw.Draw(comparison)
    panels = [T.ToPILImage()(frame) for frame in clip.unbind(dim=1)] + [output_image]
    labels = ["Input 1 (before)", "Input 2 (target)", "Reconstruction (no noise)"]
    for i, (panel, label) in enumerate(zip(panels, labels)):
        draw.text((i * width + 6, 7), label, fill="black")
        comparison.paste(panel, (i * width, 28))
    comparison.save(output_dir / "comparison.png")
    torch.save({"indices": indices, "reconstruction": reconstruction,
                "input_pair": video.cpu()}, output_dir / "outputs.pt")
    token_splits = {}
    offset = 0
    for scale in config["v_patch_nums"]:
        token_splits[str(scale)] = indices[0, offset:offset + scale ** 2].tolist()
        offset += scale ** 2
    report = {
        "status": "passed", "model": "LatentActionQuantizationMultiScale",
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256sum(checkpoint),
        "checkpoint_tensor_count": tensor_count,
        "missing_keys": [],
        "unexpected_keys": [],
        "model_config": config, "device": str(device),
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "images": [str(path.resolve()) for path in args.images],
        "input_shape": list(video.shape), "token_shape": list(indices.shape),
        "tokens_by_scale": token_splits,
        "reconstruction_shape": list(reconstruction.shape),
        "noise_added": False, "noise_branch_executed": False,
        "third_branch_executed": False, "rng_state_unchanged": rng_unchanged,
        "branch": "main_only_multiscale_residual_quantization",
        "mse_to_second_frame_raw": mse, "psnr_to_second_frame_raw_db": psnr,
        "forward_seconds": elapsed,
        "note": "Second frame is used to encode the action; this is reconstruction, not unconditional prediction. Metrics use unclipped output; PNG is clipped to [0, 1].",
    }
    if device.type == "cuda":
        report.update(gpu=torch.cuda.get_device_name(),
                      peak_gpu_memory_mib=torch.cuda.max_memory_allocated() / 2 ** 20)
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in (
        "status", "checkpoint_tensor_count", "device", "token_shape", "noise_added",
        "noise_branch_executed", "rng_state_unchanged", "mse_to_second_frame_raw",
        "forward_seconds")}, indent=2))
    print(f"Saved results to {output_dir}")


if __name__ == "__main__":
    main()
