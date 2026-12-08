"""Isolated pre-VQ scale corruption, with all other clean scales frozen."""
import argparse
import json
import math
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from einops import pack, rearrange
from torchvision import transforms as T

from laq_model.checkpoint import load_tokenizer, resolve_device, sha256sum
from laq_model.data import load_frame_sequence, rgb_frame_transform

@torch.inference_mode()
def cache_scales(vq, features):
    residual = features.clone()
    batch, _, height, width = features.shape
    cache = []
    for layer, patch in enumerate(vq.v_patch_nums):
        flat = vq._flatten_scale_input(residual, patch, layer, len(vq.v_patch_nums)).clone()
        indices, contribution, _ = vq._quantize_scale(residual, batch_size=batch,
            height=height, width=width, patch_num=patch, scale_index=layer,
            num_scales=len(vq.v_patch_nums))
        cache.append(dict(input=flat, indices=indices, contribution=contribution))
        residual = residual - contribution
    return cache


@torch.inference_mode()
def quantize_flat(vq, flat, layer, feature_shape):
    batch, _, height, width = feature_shape
    patch = vq.v_patch_nums[layer]
    indices = vq._nearest_code_indices(flat)
    quantized = vq.embedding(indices.view(batch, patch, patch)).permute(0, 3, 1, 2)
    if layer != len(vq.v_patch_nums) - 1:
        quantized = F.interpolate(quantized, size=(height, width), mode='bicubic')
    quantized = vq._quant_resi_layer(layer, len(vq.v_patch_nums))(quantized.contiguous())
    return indices, quantized


@torch.inference_mode()
def corrupt_scale(vq, cache, feature_shape, layer, ratio, noise):
    if not 0 <= ratio <= 1 or not 0 <= layer < len(cache):
        raise ValueError('Invalid corruption ratio or layer')
    if noise.shape != cache[layer]['input'].shape:
        raise ValueError('Noise shape must match the selected pre-VQ scale')
    result = list(cache)
    if ratio == 0:
        return result
    mixed = (1 - ratio) * cache[layer]['input'] + ratio * noise
    indices, contribution = quantize_flat(vq, mixed, layer, feature_shape)
    result[layer] = dict(input=mixed, indices=indices, contribution=contribution)
    return result


def ssim(x, y):
    """RGB mean SSIM; clipped [0,1], Gaussian 11/sigma1.5, valid windows."""
    x, y = x.clamp(0, 1), y.clamp(0, 1)
    axis = torch.arange(-5, 6, dtype=x.dtype, device=x.device)
    gaussian = torch.exp(-axis.square() / (2 * 1.5 ** 2))
    gaussian = gaussian / gaussian.sum()
    kernel = (gaussian[:, None] * gaussian[None, :])[None, None].expand(3, 1, 11, 11)
    conv = lambda t: F.conv2d(t, kernel, groups=3)
    mx, my = conv(x), conv(y)
    vx, vy = conv(x*x)-mx*mx, conv(y*y)-my*my
    cov = conv(x*y)-mx*my
    return (((2*mx*my+.01**2)*(2*cov+.03**2)) /
            ((mx*mx+my*my+.01**2)*(vx+vy+.03**2))).mean().item()


def metrics(prediction, source, target):
    result = {}
    for name, reference in [('initial', source), ('target', target)]:
        mse = F.mse_loss(prediction, reference).item()
        result.update({f'mse_{name}': mse, f'psnr_{name}_db': -10*math.log10(mse) if mse else None,
                       f'ssim_{name}': ssim(prediction, reference)})
    return result


def tensor_image(t):
    return T.ToPILImage()(t[0].clamp(0, 1))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, help="Optional JSON architecture for a raw checkpoint.")
    parser.add_argument("--images", type=Path, nargs=2, required=True, metavar=("BEFORE", "AFTER"))
    parser.add_argument("--trained-scale", choices=("none", "S1", "S2", "S3"), required=True,
                        help="Training constraint on the supplied checkpoint, recorded as provenance.")
    parser.add_argument("--noise-percent", nargs="+", type=int, default=list(range(0, 101, 5)),
                        help="Noise ratios in percent. Include zero to retain each scale's clean baseline.")
    parser.add_argument("--seed", type=int, default=20260919)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for frames and manifest.")
    args = parser.parse_args()
    levels = args.noise_percent
    if levels != sorted(set(levels)) or levels[0] != 0 or levels[-1] > 100:
        parser.error("--noise-percent must be sorted unique percentages in [0, 100] starting with zero.")
    return args


@torch.inference_mode()
def evaluate(args, out):
    device = resolve_device(args.device)
    model, config = load_tokenizer(args.checkpoint, device, args.model_config)
    clip = load_frame_sequence(args.images, rgb_frame_transform(model.image_size))
    video = clip.unsqueeze(0).to(device)
    first_patches = model.to_patch_emb_first_frame(video[:, :, :1])
    next_patches = model.to_patch_emb_first_frame(video[:, :, 1:2])
    first_tokens, next_tokens = model.encode(torch.cat((first_patches, next_patches), dim=1))
    first_tokens, _ = pack([first_tokens], "b * d")
    next_tokens, _ = pack([next_tokens], "b * d")
    vq = model.vq
    features = (vq.encode_spatial(next_tokens, 1) - vq.encode_spatial(first_tokens, 1)).float()
    cache = cache_scales(vq, features)

    def decode(scales):
        summed = torch.stack([item["contribution"] for item in scales]).sum(0)
        actions = vq._project_quantized(summed, features)
        h, w = model.action_token_hw
        actions = rearrange(actions, "b (h w) d -> b 1 h w d", h=h, w=w)
        return model.decode(first_patches, actions)[:, :, 0]

    clean, clean_scales = model.reconstruct_pair(video)
    torch.testing.assert_close(decode(cache), clean, rtol=1e-5, atol=1e-6)
    for cached, clean_ids in zip(cache, clean_scales.values(), strict=True):
        torch.testing.assert_close(cached["indices"].reshape_as(clean_ids), clean_ids, rtol=0, atol=0)
    source, target = video[:, :, 0].cpu(), video[:, :, 1].cpu()
    for name, tensor in (("before", source), ("after", target), ("clean", clean.cpu())):
        tensor_image(tensor).save(out / f"{name}.png")

    (out / "frames").mkdir()
    records = []
    for index, item in enumerate(cache):
        generator = torch.Generator(device="cpu").manual_seed(args.seed + index)
        sigma = item["input"].std(unbiased=False).item()
        noise = torch.randn(item["input"].shape, generator=generator).to(device) * sigma
        scale = f"S{index + 1}"
        for percent in args.noise_percent:
            changed = corrupt_scale(vq, cache, features.shape, index, percent / 100, noise)
            prediction = decode(changed).cpu()
            if not torch.isfinite(prediction).all():
                raise ValueError(f"Non-finite reconstruction at {scale}, {percent}%.")
            if percent == 0:
                torch.testing.assert_close(prediction, clean.cpu(), rtol=1e-5, atol=1e-6)
            frame = f"frames/{scale}-{percent:03d}.png"
            tensor_image(prediction).save(out / frame)
            records.append(dict(test_scale=scale, noise_percent=percent, image=frame,
                                changed_tokens=int((changed[index]["indices"] != item["indices"]).sum()),
                                **metrics(prediction, source, target)))
    manifest = dict(checkpoint=args.checkpoint.name, checkpoint_sha256=sha256sum(args.checkpoint),
                    trained_scale=args.trained_scale, images=[p.name for p in args.images],
                    image_sha256=[sha256sum(p) for p in args.images], grid_sizes=list(vq.v_patch_nums),
                    noise_percent=args.noise_percent, seed=args.seed, model_config=config,
                    protocol="isolated_pre_vq_scale_replacement",
                    noise="One Gaussian draw per scale scaled by its clean pre-VQ standard deviation.",
                    other_scales="All other clean code indices and contributions stay fixed.",
                    scope="One frame pair and one seed.", records=records)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    args = parse_args()
    out = args.output_dir.expanduser().resolve()
    if out.exists():
        raise FileExistsError(f"Use a fresh --output-dir: {out}")
    torch.set_num_threads(8)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pending = Path(temp) / "sweep"
        pending.mkdir()
        evaluate(args, pending)
        pending.rename(out)
    print(f"Wrote the scale sweep to {out}")


if __name__ == "__main__":
    main()
