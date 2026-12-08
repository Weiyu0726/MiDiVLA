#!/usr/bin/env python3
"""Strict checkpoint loading and a real three-branch LAQ forward pass."""

import argparse
import json
import platform
import time
from pathlib import Path

import torch
import torchvision
from PIL import Image, ImageDraw
from torchvision import transforms as T

from laq_model.checkpoint import load_tokenizer, resolve_device, sha256sum
from laq_model.data import load_frame_sequence, rgb_frame_transform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, help="Optional model settings in JSON")
    parser.add_argument("--images", type=Path, nargs=3, required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/checkpoint_smoke"))
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    checkpoint_path = args.checkpoint.expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    for path in args.images:
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.threads < 1:
        parser.error("--threads must be positive")

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    device = str(resolve_device(args.device))
    model, config = load_tokenizer(checkpoint_path, device, args.model_config)
    tensor_count = len(model.state_dict())
    print(f"Loaded {tensor_count} tensors strictly on {device}.", flush=True)
    height, width = model.image_size
    clip = load_frame_sequence(args.images, rgb_frame_transform(model.image_size))
    video = clip.unsqueeze(0).to(device)
    decoded = []
    captured = {}

    def capture_decoder(_module, _inputs, output):
        decoded.append(output.detach().cpu())

    def capture_vq(_module, _inputs, output):
        captured["indices"] = output[3].detach().cpu()

    decoder_hook = model.to_pixels_first_frame.register_forward_hook(capture_decoder)
    vq_hook = model.vq.register_forward_hook(capture_vq)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.perf_counter()
    try:
        with torch.inference_mode():
            losses = model(video)
        if device == "cuda":
            torch.cuda.synchronize()
    finally:
        decoder_hook.remove()
        vq_hook.remove()
    elapsed = time.perf_counter() - start

    indices = captured["indices"]
    expected_tokens = sum(scale ** 2 for scale in config["v_patch_nums"])
    if tuple(indices.shape) != (1, expected_tokens):
        raise RuntimeError(f"Unexpected token shape: {indices.shape}")
    if indices.min() < 0 or indices.max() >= config["codebook_size"]:
        raise RuntimeError("Token index outside codebook")
    if len(decoded) != 3:
        raise RuntimeError(f"Expected three decoder outputs, got {len(decoded)}")
    for output in decoded:
        if tuple(output.shape) != (1, 3, 1, height, width) or not torch.isfinite(output).all():
            raise RuntimeError("Invalid decoder output shape or non-finite values")
    loss_names = ("reconstruction_mse", "vq_loss", "unique_tokens",
                  "noise_branch_mse", "third_branch_mse")
    metrics = {name: float(value) for name, value in zip(loss_names, losses)}
    if not all(torch.isfinite(torch.tensor(value)) for value in metrics.values()):
        raise RuntimeError("Non-finite loss")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    recon_x2, recon_x1, recon_x3 = [output[0, :, 0] for output in decoded]
    panels = [*clip.unbind(dim=1), recon_x1, recon_x2, recon_x3]
    labels = ["Input x1", "Input x2", "Input x3", "Noise branch -> x1",
              "Main branch -> x2", "Third branch -> x3"]
    grid = Image.new("RGB", (width * 3, (height + 24) * 2), "white")
    draw = ImageDraw.Draw(grid)
    for index, (panel, label) in enumerate(zip(panels, labels)):
        x, y = (index % 3) * width, (index // 3) * (height + 24)
        draw.text((x + 8, y + 6), label, fill="black")
        grid.paste(T.ToPILImage()(panel.clamp(0, 1)), (x, y + 24))
    grid.save(output_dir / "reconstruction.png")
    torch.save({"indices": indices, "recon_x1": recon_x1,
                "recon_x2": recon_x2, "recon_x3": recon_x3}, output_dir / "outputs.pt")
    tokens_by_scale = {}
    offset = 0
    for scale in config["v_patch_nums"]:
        tokens_by_scale[str(scale)] = indices[0, offset:offset + scale ** 2].tolist()
        offset += scale ** 2
    report = {
        "status": "passed", "checkpoint_loaded": True,
        "checkpoint": str(checkpoint_path), "checkpoint_sha256": sha256sum(checkpoint_path),
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "checkpoint_tensor_count": tensor_count,
        "missing_keys": [], "unexpected_keys": [],
        "python": platform.python_version(), "torch": torch.__version__,
        "torchvision": torchvision.__version__, "cuda_runtime": torch.version.cuda,
        "device": device, "model_config": config,
        "degeneration_config": {"scale_index": model.vq.degeneration_scale_index,
                                "noise_ratio": model.vq.degeneration_noise_ratio},
        "images": [str(path.resolve()) for path in args.images],
        "input_shape": list(video.shape), "token_shape": list(indices.shape),
        "tokens_by_scale": tokens_by_scale,
        "reconstruction_shapes": [list(output.shape) for output in decoded],
        "metrics": metrics, "forward_seconds": elapsed,
        "note": "Single local image triplet smoke test; not a dataset quality evaluation.",
    }
    if device == "cuda":
        report.update(gpu=torch.cuda.get_device_name(),
                      cuda_capability=list(torch.cuda.get_device_capability()),
                      peak_gpu_memory_mib=torch.cuda.max_memory_allocated() / 2 ** 20)
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"Saved report and reconstructions to {output_dir}")


if __name__ == "__main__":
    main()
