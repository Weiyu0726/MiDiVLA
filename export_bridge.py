#!/usr/bin/env python3
"""Export every residual scale for each valid BridgeData frame pair."""

import argparse
import json
import os
import re
from dataclasses import dataclass
from glob import glob
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from laq_model import LatentActionQuantizationMultiScale
from laq_model.checkpoint import load_tokenizer, resolve_device
from laq_model.data import load_frame_sequence, rgb_frame_transform


@dataclass
class BridgeSample:
    file_path: str
    instruction: str
    vision: List[str]
    current_image_path: Path
    future_image_path: Path


class BridgePairDataset(Dataset):
    def __init__(self, samples: Sequence[BridgeSample], image_size):
        self.samples = samples
        self.transform = rgb_frame_transform(image_size)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        paths = (sample.current_image_path, sample.future_image_path)
        return load_frame_sequence(paths, self.transform), index


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input-file", "--input_file", help="One Bridge JSONL shard")
    source.add_argument("--input-pattern", "--input_pattern", help="Quoted glob for JSONL shards")
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--output-file", "--output_file", help="Destination for one input shard")
    destination.add_argument("--output-dir", "--output_dir", default="outputs/bridge",
                             help="Destination directory, preserving each input basename")
    parser.add_argument("--image-root", "--image_root", required=True, help="Root of extracted frames")
    parser.add_argument("--checkpoint", "--laq_checkpoint", dest="checkpoint", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, help="Optional model settings in JSON")
    parser.add_argument("--offset", type=int, default=10, help="Number of frames between observations")
    parser.add_argument("--batch-size", "--batch_size", type=int, default=32)
    parser.add_argument("--num-workers", "--num_workers", type=int, default=0,
                        help="Loader workers. Zero reads frames in the current process.")
    parser.add_argument("--device", default="auto", help="auto, cpu or a CUDA device")
    parser.add_argument("--max-files", "--max_files", type=int)
    parser.add_argument("--max-samples-per-file", "--max_samples_per_file", type=int)
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output shards")
    parser.add_argument("--codebook_size", type=int)
    parser.add_argument("--code_seq_len", type=int)
    parser.add_argument("--spatial_depth", type=int)
    parser.add_argument("--temporal_depth", type=int)
    parser.add_argument("--image_size", type=int)
    parser.add_argument("--v_patch_nums", type=int, nargs="+")
    args = parser.parse_args()
    if args.output_file and not args.input_file:
        parser.error("--output-file requires --input-file")
    if args.num_workers < 0 or any(value is not None and value < 1 for value in (
        args.batch_size, args.offset, args.max_files, args.max_samples_per_file
    )):
        parser.error("Use positive limits, offset and batch size, and nonnegative num-workers")
    return args


def expand_input_paths(args) -> List[Path]:
    if args.input_file:
        input_paths = [Path(args.input_file).expanduser().resolve()]
    else:
        input_paths = [Path(path).resolve() for path in sorted(glob(args.input_pattern))]

    if args.max_files is not None:
        input_paths = input_paths[: args.max_files]

    if not input_paths:
        raise FileNotFoundError(f"未找到任何输入 JSONL 文件: {args.input_file or args.input_pattern}")

    for input_path in input_paths:
        if not input_path.exists():
            raise FileNotFoundError(f"输入 JSONL 文件不存在: {input_path}")

    return input_paths


def flatten_vision_tokens(vision: Any) -> List[str]:
    flattened: List[str] = []
    if not isinstance(vision, list):
        raise TypeError(f"vision 字段应为 list，实际是 {type(vision).__name__}")

    for item in vision:
        if isinstance(item, list):
            flattened.extend(str(value) for value in item)
        else:
            flattened.append(str(item))

    return flattened


def resolve_future_frame_path(current_path: Path, offset: int) -> Optional[Path]:
    match = re.match(r"^(.*?)(\d+)$", current_path.stem)
    if not match:
        return None

    prefix, digits = match.groups()
    next_index = int(digits) + offset
    future_stem = f"{prefix}{next_index:0{len(digits)}d}"
    return current_path.with_name(f"{future_stem}{current_path.suffix}")


def collect_samples(
    input_path: Path,
    image_root: Path,
    offset: int,
    max_samples_per_file: Optional[int] = None,
) -> Tuple[List[BridgeSample], Dict[str, int]]:
    samples: List[BridgeSample] = []
    stats = {
        "total_records": 0,
        "valid_records": 0,
        "missing_current": 0,
        "missing_future": 0,
        "bad_records": 0,
    }

    with input_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            stats["total_records"] += 1

            try:
                record = json.loads(line)
                file_path = record["file_path"]
                instruction = record["instruction"]
                vision = flatten_vision_tokens(record["vision"])
                current_image_path = image_root / file_path
            except (ValueError, KeyError, TypeError) as exc:
                print(f"Skipping invalid record at {input_path}:{line_number} ({exc})")
                stats["bad_records"] += 1
                continue

            if not current_image_path.is_file():
                stats["missing_current"] += 1
                continue

            future_image_path = resolve_future_frame_path(current_image_path, offset)
            if future_image_path is None or not future_image_path.is_file():
                stats["missing_future"] += 1
                continue

            samples.append(
                BridgeSample(
                    file_path=file_path,
                    instruction=instruction,
                    vision=vision,
                    current_image_path=current_image_path,
                    future_image_path=future_image_path,
                )
            )
            stats["valid_records"] += 1

            if max_samples_per_file is not None and len(samples) >= max_samples_per_file:
                break

    return samples, stats


def build_output_entry(sample: BridgeSample, indices: List[int], v_patch_nums: Sequence[int]) -> Dict[str, Any]:
    """Write the full target and each scale's slice in the historical JSONL format."""
    expected = sum(side ** 2 for side in v_patch_nums)
    if len(indices) != expected:
        raise ValueError(f"Expected {expected} IDs across all scales, got {len(indices)}")
    full = [str(token) for token in indices]
    scales = {}
    start = 0
    for scale, side in enumerate(v_patch_nums, start=1):
        end = start + side ** 2
        scales[f"delta{scale}"] = full[start:end]
        start = end
    return {
        "file_path": sample.file_path,
        "instruction": sample.instruction,
        "vision": sample.vision,
        "delta": full,
        **scales,
        "fields": ",".join(("[instruction]", "[vision]", "delta", *scales)),
    }


def infer_file(
    input_path: Path,
    output_path: Path,
    samples: Sequence[BridgeSample],
    model: LatentActionQuantizationMultiScale,
    args,
    device: torch.device,
):
    dataset = BridgePairDataset(samples, image_size=model.image_size)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    pending = NamedTemporaryFile(mode="w", encoding="utf-8", dir=output_path.parent,
                                 prefix=f".{output_path.name}.", delete=False)
    temporary = Path(pending.name)
    try:
        with pending as stream:
            for video_batch, sample_indices in tqdm(dataloader, desc=input_path.name):
                ids_by_scale = model.encode_pair_ids(video_batch.to(device, non_blocking=True))
                all_ids = torch.cat(list(ids_by_scale.values()), dim=1).cpu().tolist()
                for ids, sample_index in zip(all_ids, sample_indices.tolist(), strict=True):
                    record = build_output_entry(samples[sample_index], ids, model.vq.v_patch_nums)
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        if args.overwrite:
            os.replace(temporary, output_path)
        else:
            os.link(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)


def resolve_output_path(args, input_path: Path) -> Path:
    if args.input_file and args.output_file:
        return Path(args.output_file).expanduser().resolve()

    output_dir = Path(args.output_dir).expanduser().resolve()
    return output_dir / input_path.name


def main():
    args = parse_args()

    image_root = Path(args.image_root).expanduser().resolve()
    if not image_root.exists():
        raise FileNotFoundError(f"image_root 不存在: {image_root}")

    checkpoint_path = args.checkpoint.expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"laq_checkpoint 不存在: {checkpoint_path}")

    input_paths = expand_input_paths(args)
    destinations = [resolve_output_path(args, path) for path in input_paths]
    if len(set(destinations)) != len(destinations) or set(destinations).intersection(input_paths):
        raise ValueError("Each output must be unique and different from every input shard")
    device = resolve_device(args.device)

    print(f"device: {device}")
    print(f"image_root: {image_root}")
    print(f"laq_checkpoint: {checkpoint_path}")
    print(f"input_files: {len(input_paths)}")

    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 8))
    overrides = {name: getattr(args, name) for name in (
        "image_size", "code_seq_len", "v_patch_nums", "spatial_depth", "temporal_depth", "codebook_size"
    ) if getattr(args, name) is not None}
    model, _ = load_tokenizer(checkpoint_path, device, args.model_config, overrides)

    total_written = 0
    total_skipped = 0

    for input_path, output_path in zip(input_paths, destinations, strict=True):
        if output_path.exists() and not args.overwrite:
            print(f"跳过已存在输出: {output_path}")
            continue

        samples, stats = collect_samples(
            input_path=input_path,
            image_root=image_root,
            offset=args.offset,
            max_samples_per_file=args.max_samples_per_file,
        )

        skipped = stats["total_records"] - stats["valid_records"]
        total_skipped += skipped

        print(f"\n处理输入: {input_path}")
        print(f"输出路径: {output_path}")
        print(
            "统计: "
            f"total={stats['total_records']} "
            f"valid={stats['valid_records']} "
            f"missing_current={stats['missing_current']} "
            f"missing_future={stats['missing_future']} "
            f"bad_records={stats['bad_records']}"
        )

        if not samples:
            print("警告: 没有可处理样本，跳过该文件")
            continue

        infer_file(
            input_path=input_path,
            output_path=output_path,
            samples=samples,
            model=model,
            args=args,
            device=device,
        )
        total_written += len(samples)

    print("\n完成")
    print(f"写入样本数: {total_written}")
    print(f"跳过样本数: {total_skipped}")


if __name__ == "__main__":
    main()
