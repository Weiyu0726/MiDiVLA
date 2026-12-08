from bisect import bisect_right
from itertools import accumulate
import os
from pathlib import Path
import random
import re

from PIL import Image

import torch
from torch.utils.data import Dataset

from torchvision import transforms as T


def _as_rgb(image):
    return image if image.mode == "RGB" else image.convert("RGB")


def rgb_frame_transform(size):
    size = (size, size) if isinstance(size, int) else tuple(size)
    return T.Compose([_as_rgb, T.Resize(size), T.ToTensor()])


def load_frame_sequence(paths, transform):
    """Read an ordered clip as a [channels, time, height, width] tensor."""
    frames = []
    for path in paths:
        with Image.open(path) as image:
            frames.append(transform(image))
    return torch.stack(frames, dim=1)


class ImageVideoDataset(Dataset):
    def __init__(
        self,
        folder,
        image_size,
        offset=5,
        third_offset_range=None,
        dataset_name="generic",
        dataset_split="all",
        sequence_temporal_configs=None,
        max_retry=10,
    ):
        super().__init__()

        self.folder = Path(folder)
        self.image_size = self._normalize_image_size(image_size)
        self.offset = int(offset)
        self.third_offset_range = self._normalize_third_offset_range(third_offset_range)
        self.sequence_temporal_configs = self._normalize_sequence_temporal_configs(sequence_temporal_configs)
        self.dataset_name = str(dataset_name or "generic").lower()
        self.dataset_split = str(dataset_split or "all").lower()
        self.max_retry = max_retry
        self.valid_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
        self.frame_index_pattern = re.compile(r'(\d+)$')

        self.transform = rgb_frame_transform(self.image_size)

        sequence_data = self._filter_sequence_data(self._discover_sequences())

        self.sequence_dirs = []
        self.folder_list = []
        self.sequence_frames = []
        self.sequence_offsets = []
        self.sequence_third_offset_ranges = []
        self.sequence_group_names = []
        self.sequence_sample_counts = []

        for sequence_dir, frame_list in sequence_data:
            sequence_offset, sequence_third_offset_range = self._temporal_config_for_sequence(sequence_dir)
            sequence_group_name = self._sequence_group_name(sequence_dir) or "unknown"

            if sequence_third_offset_range is None:
                sample_count = len(frame_list) - 2 * sequence_offset
            else:
                min_third_offset, _ = sequence_third_offset_range
                sample_count = len(frame_list) - sequence_offset - min_third_offset
            if sample_count <= 0:
                continue

            self.sequence_dirs.append(sequence_dir)
            self.folder_list.append(str(sequence_dir.relative_to(self.folder)))
            self.sequence_frames.append(tuple(str(path) for path in frame_list))
            self.sequence_offsets.append(sequence_offset)
            self.sequence_third_offset_ranges.append(sequence_third_offset_range)
            self.sequence_group_names.append(sequence_group_name)
            self.sequence_sample_counts.append(sample_count)

        self.sequence_sample_offsets = list(accumulate(self.sequence_sample_counts))
        self.num_samples = self.sequence_sample_offsets[-1] if self.sequence_sample_offsets else 0

        if self.num_samples == 0:
            raise RuntimeError(
                f"No valid frame triplets found under {self.folder}. "
                "Expected folders containing image sequences such as frame00001.jpg."
            )

    def _normalize_image_size(self, image_size):
        if isinstance(image_size, int):
            return (image_size, image_size)

        if isinstance(image_size, (tuple, list)) and len(image_size) == 2:
            height, width = map(int, image_size)
            return (height, width)

        raise ValueError(f"image_size must be an int or a pair of ints, got {image_size!r}")

    def _normalize_third_offset_range(self, third_offset_range):
        if third_offset_range is None:
            return None

        try:
            min_offset, max_offset = third_offset_range
        except (TypeError, ValueError):
            raise ValueError("third_offset_range must contain exactly two integers: (min_offset, max_offset)")
        min_offset, max_offset = map(int, (min_offset, max_offset))

        if min_offset <= 0:
            raise ValueError("third_offset_range min_offset must be positive")

        if max_offset < min_offset:
            raise ValueError("third_offset_range max_offset must be >= min_offset")

        return min_offset, max_offset

    def _normalize_sequence_temporal_configs(self, sequence_temporal_configs):
        if not sequence_temporal_configs:
            return {}

        normalized_configs = {}
        for group_name, config in sequence_temporal_configs.items():
            if config is None:
                continue

            offset = int(config.get("offset", self.offset))
            if offset <= 0:
                raise ValueError(f"offset for sequence group {group_name!r} must be positive")

            third_offset_range = self._normalize_third_offset_range(
                config.get("third_offset_range", self.third_offset_range)
            )
            normalized_configs[str(group_name).lower()] = {
                "offset": offset,
                "third_offset_range": third_offset_range,
            }

        return normalized_configs

    def _sequence_group_name(self, sequence_dir: Path):
        try:
            relative_parts = sequence_dir.relative_to(self.folder).parts
        except ValueError:
            relative_parts = sequence_dir.parts

        if not relative_parts:
            return None

        return relative_parts[0].lower()

    def _temporal_config_for_sequence(self, sequence_dir: Path):
        group_name = self._sequence_group_name(sequence_dir)
        group_config = self.sequence_temporal_configs.get(group_name)

        if group_config is None:
            return self.offset, self.third_offset_range

        return group_config["offset"], group_config["third_offset_range"]

    def _frame_sort_key(self, path: Path):
        match = self.frame_index_pattern.search(path.stem)
        if match:
            return int(match.group(1))
        return path.stem

    def _list_frames(self, sequence_dir: Path):
        frame_paths = []
        with os.scandir(sequence_dir) as entries:
            for entry in entries:
                if not entry.is_file():
                    continue
                suffix = Path(entry.name).suffix.lower()
                if suffix in self.valid_suffixes:
                    frame_paths.append(Path(entry.path))
        return sorted(frame_paths, key=self._frame_sort_key)

    def _discover_sequences(self):
        direct_children = sorted(path for path in self.folder.iterdir() if path.is_dir())

        one_level_sequences = []
        for path in direct_children:
            frame_list = self._list_frames(path)
            if frame_list:
                one_level_sequences.append((path, frame_list))
        if one_level_sequences:
            return one_level_sequences

        two_level_sequences = []
        for task_dir in direct_children:
            for subdir in sorted(path for path in task_dir.iterdir() if path.is_dir()):
                frame_list = self._list_frames(subdir)
                if frame_list:
                    two_level_sequences.append((subdir, frame_list))
        if two_level_sequences:
            return two_level_sequences

        sequence_dirs = []
        for root, _, files in os.walk(self.folder):
            frame_names = [name for name in files if Path(name).suffix.lower() in self.valid_suffixes]
            if not frame_names:
                continue

            root_path = Path(root)
            frame_paths = sorted((root_path / name for name in frame_names), key=self._frame_sort_key)
            sequence_dirs.append((root_path, frame_paths))

        return sorted(sequence_dirs, key=lambda item: item[0])

    def _filter_sequence_data(self, sequence_data):
        if self.dataset_name in {"generic", "sthv2", "somethingv2", "egodex"}:
            return sequence_data

        if self.dataset_name != "bridge_v2":
            raise ValueError(
                f"Unsupported dataset_name={self.dataset_name!r}. "
                "Expected one of: generic, sthv2, somethingv2, egodex, bridge_v2."
            )

        if self.dataset_split not in {"all", "train", "test"}:
            raise ValueError(
                f"Unsupported dataset_split={self.dataset_split!r} for BridgeData V2. "
                "Expected one of: all, train, test."
            )

        if self.dataset_split == "all":
            shard_prefixes = ("bridge-train.tfrecord-", "bridge-test.tfrecord-")
        elif self.dataset_split == "train":
            shard_prefixes = ("bridge-train.tfrecord-",)
        else:
            shard_prefixes = ("bridge-test.tfrecord-",)

        filtered_sequence_data = []
        for sequence_dir, frame_list in sequence_data:
            try:
                relative_parts = sequence_dir.relative_to(self.folder).parts
            except ValueError:
                relative_parts = sequence_dir.parts

            if not relative_parts:
                continue

            shard_dir = relative_parts[0]
            if shard_dir.startswith(shard_prefixes):
                filtered_sequence_data.append((sequence_dir, frame_list))

        if filtered_sequence_data:
            return filtered_sequence_data

        raise RuntimeError(
            f"No BridgeData V2 sequences matched split={self.dataset_split!r} under {self.folder}. "
            "Expected shard directories such as bridge-train.tfrecord-00000-of-01024/episode_0000."
        )

    def __len__(self):
        return self.num_samples

    def sample_counts_by_group(self):
        counts = {}
        for group_name, sample_count in zip(self.sequence_group_names, self.sequence_sample_counts):
            counts[group_name] = counts.get(group_name, 0) + sample_count
        return counts

    def sample_ranges_by_group(self):
        ranges = {}
        start = 0
        for group_name, sample_count in zip(self.sequence_group_names, self.sequence_sample_counts):
            end = start + sample_count
            ranges.setdefault(group_name, []).append((start, end))
            start = end
        return ranges

    def target_group_ratios_for_max_ratios(self, group_max_ratios):
        counts = self.sample_counts_by_group()
        if not counts:
            return counts, {}

        normalized_caps = {}
        for group_name, max_ratio in (group_max_ratios or {}).items():
            normalized_group_name = str(group_name).lower()
            if normalized_group_name in counts:
                normalized_caps[normalized_group_name] = max(0.0, min(1.0, float(max_ratio)))
        if not normalized_caps:
            return counts, {}

        total_count = sum(counts.values())
        natural_ratios = {group_name: count / total_count for group_name, count in counts.items()}
        target_ratios = {}
        remaining_ratio = 1.0
        uncapped_groups = []

        for group_name, count in counts.items():
            if group_name in normalized_caps:
                target_ratio = min(natural_ratios[group_name], normalized_caps[group_name])
                target_ratios[group_name] = target_ratio
                remaining_ratio -= target_ratio
            else:
                uncapped_groups.append(group_name)

        remaining_ratio = max(0.0, remaining_ratio)
        if uncapped_groups:
            uncapped_count = sum(counts[group_name] for group_name in uncapped_groups)
            for group_name in uncapped_groups:
                target_ratios[group_name] = remaining_ratio * counts[group_name] / uncapped_count
        else:
            ratio_sum = sum(target_ratios.values())
            if ratio_sum > 0:
                target_ratios = {
                    group_name: target_ratio / ratio_sum
                    for group_name, target_ratio in target_ratios.items()
                }

        return counts, target_ratios

    def sample_weights_for_group_max_ratios(self, group_max_ratios):
        counts, target_ratios = self.target_group_ratios_for_max_ratios(group_max_ratios)
        if not target_ratios:
            return None, counts, {}

        weights = torch.empty(self.num_samples, dtype=torch.double)
        start = 0
        for group_name, sample_count in zip(self.sequence_group_names, self.sequence_sample_counts):
            end = start + sample_count
            weights[start:end] = target_ratios[group_name] / counts[group_name]
            start = end

        return weights, counts, target_ratios

    def _resolve_sample(self, index):
        if index < 0:
            index += self.num_samples
        if index < 0 or index >= self.num_samples:
            raise IndexError(index)

        sequence_index = bisect_right(self.sequence_sample_offsets, index)
        previous_offset = self.sequence_sample_offsets[sequence_index - 1] if sequence_index > 0 else 0
        start_frame_index = index - previous_offset
        return sequence_index, start_frame_index

    def __getitem__(self, index):
        original_index = index
        for attempt in range(self.max_retry):
            try:
                sequence_index, idx1 = self._resolve_sample(index)
                img_list = self.sequence_frames[sequence_index]
                offset = self.sequence_offsets[sequence_index]
                third_offset_range = self.sequence_third_offset_ranges[sequence_index]

                idx2 = idx1 + offset
                if third_offset_range is None:
                    idx3 = idx2 + offset
                else:
                    min_third_offset, max_third_offset = third_offset_range
                    max_valid_third_offset = min(max_third_offset, len(img_list) - 1 - idx2)
                    if max_valid_third_offset < min_third_offset:
                        raise IndexError(
                            f"No valid third frame for index={index}, sequence={self.sequence_dirs[sequence_index]}"
                        )
                    idx3 = idx2 + random.randint(min_third_offset, max_valid_third_offset)

                paths = (img_list[idx1], img_list[idx2], img_list[idx3])
                return load_frame_sequence(paths, self.transform)

            except Exception as exc:
                print(f"[Data Read Error] index={index}, attempt={attempt + 1}: {exc}")
                index = random.randrange(len(self))

        raise RuntimeError(
            f"Failed to fetch a valid sample after {self.max_retry} retries, original index={original_index}"
        )
