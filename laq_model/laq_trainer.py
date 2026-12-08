from bisect import bisect_right
from itertools import accumulate
from math import ceil, floor
import os
from pathlib import Path

import torch
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import DistributedType
from beartype import beartype
from ema_pytorch import EMA
from torch import nn
from torch.utils.data import DataLoader
from torchvision.utils import make_grid, save_image

from laq_model.data import ImageVideoDataset
from laq_model.optimizer import get_optimizer


def noop(*args, **kwargs):
    pass


def cycle(dl):
    while True:
        for data in dl:
            yield data


def resolve_dataloader_num_workers(batch_size, configured_num_workers=None):
    if configured_num_workers is not None:
        return max(0, int(configured_num_workers))

    env_num_workers = os.environ.get('LAQ_NUM_WORKERS')
    if env_num_workers is not None:
        return max(0, int(env_num_workers))

    cpu_count = os.cpu_count() or 4
    return max(1, min(8, cpu_count))


class GroupRatioBatchSampler:
    def __init__(
        self,
        dataset,
        batch_size,
        group_max_ratios,
        *,
        group_counts=None,
        target_group_ratios=None,
        drop_last=True,
        seed=0,
    ):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.epoch = 0
        self.group_max_ratios = {
            str(group_name).lower(): max(0.0, min(1.0, float(max_ratio)))
            for group_name, max_ratio in (group_max_ratios or {}).items()
        }

        if group_counts is None or target_group_ratios is None:
            group_counts, target_group_ratios = dataset.target_group_ratios_for_max_ratios(self.group_max_ratios)
        self.group_counts = group_counts
        self.target_group_ratios = target_group_ratios
        if not self.target_group_ratios:
            raise ValueError('No matching dataset groups for group-ratio batch sampling')

        group_ranges = dataset.sample_ranges_by_group()
        self.group_names = [
            group_name for group_name, target_ratio in self.target_group_ratios.items()
            if target_ratio > 0 and group_name in group_ranges
        ]
        if not self.group_names:
            raise ValueError('No non-empty dataset groups for group-ratio batch sampling')

        self.group_ranges = {group_name: group_ranges[group_name] for group_name in self.group_names}
        self.group_cumulative_counts = {
            group_name: list(accumulate(end - start for start, end in ranges))
            for group_name, ranges in self.group_ranges.items()
        }
        self.batch_group_counts = self._batch_group_counts()

    def _batch_group_counts(self):
        raw_counts = {
            group_name: self.batch_size * self.target_group_ratios[group_name]
            for group_name in self.group_names
        }
        max_counts = {}
        batch_counts = {}
        for group_name, raw_count in raw_counts.items():
            max_ratio = self.group_max_ratios.get(group_name)
            max_count = self.batch_size if max_ratio is None else floor(self.batch_size * max_ratio)
            max_counts[group_name] = max(0, max_count)
            batch_counts[group_name] = min(floor(raw_count), max_counts[group_name])

        remaining = self.batch_size - sum(batch_counts.values())
        candidates = sorted(
            self.group_names,
            key=lambda group_name: (
                raw_counts[group_name] - batch_counts[group_name],
                self.target_group_ratios[group_name],
            ),
            reverse=True,
        )
        while remaining > 0:
            progressed = False
            for group_name in candidates:
                if batch_counts[group_name] >= max_counts[group_name]:
                    continue
                batch_counts[group_name] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
            if not progressed:
                break

        if remaining > 0:
            batch_counts[candidates[0]] += remaining

        return {
            group_name: count
            for group_name, count in batch_counts.items()
            if count > 0
        }

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        self.epoch += 1

        for _ in range(len(self)):
            batch = []
            for group_name, count in self.batch_group_counts.items():
                for _ in range(count):
                    batch.append(self._sample_index(group_name, generator))
            permutation = torch.randperm(len(batch), generator=generator).tolist()
            yield [batch[index] for index in permutation]

    def __len__(self):
        if self.drop_last:
            return len(self.dataset) // self.batch_size
        return ceil(len(self.dataset) / self.batch_size)

    def _sample_index(self, group_name, generator):
        total_count = self.group_counts[group_name]
        sample_offset = int(torch.randint(total_count, (1,), generator=generator).item())
        cumulative_counts = self.group_cumulative_counts[group_name]
        range_index = bisect_right(cumulative_counts, sample_offset)
        previous_count = cumulative_counts[range_index - 1] if range_index > 0 else 0
        range_start, _ = self.group_ranges[group_name][range_index]
        return range_start + sample_offset - previous_count


@beartype
class LAQTrainer(nn.Module):
    def __init__(
        self,
        vae,
        *,
        num_train_steps,
        batch_size,
        folder,
        traj_info=None,
        train_on_images=False,
        lr=3e-4,
        grad_accum_every=1,
        wd=0.,
        max_grad_norm=0.5,
        discr_max_grad_norm=None,
        save_results_every=50,
        save_model_every=9998,
        results_folder='./results',
        use_ema=True,
        ema_update_after_step=0,
        ema_update_every=1,
        accelerate_kwargs: dict | None = None,
        weights=None,
        offsets=None,
        third_offset_range=None,
        sequence_temporal_configs=None,
        dataset_name="generic",
        dataset_split="all",
        dataloader_num_workers=None,
        dataloader_prefetch_factor=4,
        dataloader_persistent_workers=True,
        max_group_sample_ratios=None,
        group_sample_weights=None,
        vq_loss_weight=0.1,
        degeneration_loss_weight=0.05,
        composition_final_weight=0.02,
        composition_start_step=2000,
        composition_ramp_steps=10_000,
        model_config=None,
        log_offline=False,
    ):
        super().__init__()
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        self.accelerator = Accelerator(**(accelerate_kwargs or {}), kwargs_handlers=[ddp_kwargs])

        self.vae = vae
        self.model_config = model_config
        self.log_offline = log_offline
        self.log_run = None
        self.lr = lr

        self.use_ema = use_ema
        if self.is_main and use_ema:
            self.ema_vae = EMA(vae, update_after_step=ema_update_after_step, update_every=ema_update_every)

        self.register_buffer('steps', torch.Tensor([0]))

        self.num_train_steps = num_train_steps
        self.batch_size = batch_size
        self.grad_accum_every = grad_accum_every
        self.mse_loss_weight = vq_loss_weight
        self.noise_loss_weight = degeneration_loss_weight
        self.third_branch_final_weight = composition_final_weight
        self.third_branch_start_step = composition_start_step
        self.third_branch_ramp_steps = composition_ramp_steps

        # Older LAQ modules may carry a discriminator. Only optimize the tokenizer.
        if hasattr(vae, "discr"):
            vae.discr = None
        self.optim = get_optimizer(vae.parameters(), lr=lr, wd=wd)

        self.max_grad_norm = max_grad_norm

        self.train_on_images = train_on_images
        self.dataset_name = dataset_name
        self.dataset_split = dataset_split

        self.ds = ImageVideoDataset(
            folder,
            vae.image_size,
            offset=offsets,
            third_offset_range=third_offset_range,
            sequence_temporal_configs=sequence_temporal_configs,
            dataset_name=dataset_name,
            dataset_split=dataset_split,
        )

        self.valid_ds = self.ds
        self.max_group_sample_ratios = max_group_sample_ratios or {}
        self.dataloader_num_workers = resolve_dataloader_num_workers(
            batch_size,
            configured_num_workers=dataloader_num_workers,
        )
        env_prefetch_factor = os.environ.get('LAQ_PREFETCH_FACTOR')
        self.dataloader_prefetch_factor = int(env_prefetch_factor or dataloader_prefetch_factor)
        persistent_workers_env = os.environ.get('LAQ_PERSISTENT_WORKERS')
        if persistent_workers_env is None:
            self.dataloader_persistent_workers = dataloader_persistent_workers
        else:
            self.dataloader_persistent_workers = persistent_workers_env.lower() not in {'0', 'false', 'no'}
        self.pin_memory = torch.cuda.is_available()

        batch_sampler = None
        sample_group_counts = {}
        target_group_ratios = {}
        batch_group_counts = {}
        if group_sample_weights:
            sample_group_counts = self.ds.sample_counts_by_group()
            if set(group_sample_weights) != set(sample_group_counts):
                raise ValueError(f"Mix weights must match the groups with frame triplets: {sorted(sample_group_counts)}")
            weight_sum = sum(group_sample_weights.values())
            target_group_ratios = {group: weight / weight_sum for group, weight in group_sample_weights.items()}
        elif self.max_group_sample_ratios:
            sample_group_counts, target_group_ratios = self.ds.target_group_ratios_for_max_ratios(
                self.max_group_sample_ratios
            )
        if target_group_ratios:
            batch_sampler = GroupRatioBatchSampler(
                self.ds,
                batch_size,
                self.max_group_sample_ratios,
                group_counts=sample_group_counts,
                target_group_ratios=target_group_ratios,
                drop_last=True,
                seed=self.accelerator.process_index,
            )
            batch_group_counts = batch_sampler.batch_group_counts

        loader_kwargs = dict(num_workers=self.dataloader_num_workers, pin_memory=self.pin_memory)
        if self.dataloader_num_workers > 0:
            loader_kwargs.update(
                persistent_workers=self.dataloader_persistent_workers,
                prefetch_factor=self.dataloader_prefetch_factor,
            )

        if batch_sampler is None:
            self.dl = DataLoader(self.ds, batch_size=batch_size, shuffle=True, drop_last=True, **loader_kwargs)
        else:
            self.dl = DataLoader(self.ds, batch_sampler=batch_sampler, **loader_kwargs)
        self.valid_dl = DataLoader(self.valid_ds, batch_size=batch_size, shuffle=False, **loader_kwargs)

        if len(self.dl) == 0:
            raise ValueError("No full training batch. Reduce --batch-size or supply more frames.")
        self.vae, self.optim, self.dl = self.accelerator.prepare(self.vae, self.optim, self.dl)

        self.dl_iter = cycle(self.dl)
        self.valid_dl_iter = cycle(self.valid_dl)

        self.save_model_every = save_model_every
        self.save_results_every = save_results_every

        self.results_folder = Path(results_folder)
        self.results_folder.mkdir(parents=True, exist_ok=True)
        self.print(
            'Dataset config: '
            f'name={self.dataset_name}, '
            f'split={self.dataset_split}, '
            f'root={folder}, '
            f'sequences={len(self.ds.sequence_dirs)}, '
            f'samples={len(self.ds)}, '
            f'offset={offsets}, '
            f'third_offset_range={third_offset_range}, '
            f'sequence_temporal_configs={sequence_temporal_configs or "none"}'
        )
        self.print(
            'DataLoader config: '
            f'num_workers={self.dataloader_num_workers}, '
            f'pin_memory={self.pin_memory}, '
            f'persistent_workers={self.dataloader_num_workers > 0 and self.dataloader_persistent_workers}, '
            f'prefetch_factor={self.dataloader_prefetch_factor if self.dataloader_num_workers > 0 else "n/a"}, '
            f'sampler={"group_ratio_batch" if batch_sampler is not None else "shuffle"}'
        )
        if batch_sampler is not None:
            self.print(
                'Group-ratio batch sampler config: '
                f'sample_counts={sample_group_counts}, '
                f'target_ratios={target_group_ratios}, '
                f'batch_counts={batch_group_counts}'
            )

    def model_checkpoint(self):
        weights = self.accelerator.get_state_dict(self.vae)
        if self.model_config is None:
            return {"model": weights}
        vq = self.accelerator.unwrap_model(self.vae).vq
        degeneration = {"scale_index": vq.degeneration_scale_index, "noise_ratio": vq.degeneration_noise_ratio}
        return {"model": weights, "model_config": self.model_config, "degeneration_config": degeneration}

    def save(self, path):
        if not self.is_main:
            return
        pkg = self.model_checkpoint()
        pkg.update(optim=self.optim.state_dict(), steps=self.steps.item())
        torch.save(pkg, path)

    def load(self, path):
        pkg = torch.load(path, map_location="cpu", weights_only=True)
        vae = self.accelerator.unwrap_model(self.vae)
        torch.nn.Module.load_state_dict(vae, pkg["model"], strict=True)
        self.optim.load_state_dict(pkg["optim"])
        self.steps.fill_(pkg["steps"])

    def print(self, msg):
        self.accelerator.print(msg)

    def get_third_branch_weight(self, steps):
        if steps < self.third_branch_start_step:
            return 0.0

        ramp_progress = (steps - self.third_branch_start_step) / self.third_branch_ramp_steps
        ramp_progress = max(0.0, min(1.0, ramp_progress))
        return self.third_branch_final_weight * ramp_progress

    @property
    def device(self):
        return self.accelerator.device

    @property
    def is_distributed(self):
        return not (self.accelerator.distributed_type == DistributedType.NO and self.accelerator.num_processes == 1)

    @property
    def is_main(self):
        return self.accelerator.is_main_process

    @property
    def is_local_main(self):
        return self.accelerator.is_local_main_process

    @torch.no_grad()
    def _save_preview(self, model, device, name):
        model.eval()
        frames = next(self.valid_dl_iter).to(device, non_blocking=self.pin_memory)
        reconstruction = model(frames, return_recons_only=True)
        if self.train_on_images:
            panels = (frames, reconstruction)
        else:
            target_index = min(1, frames.shape[2] - 1)
            panels = (frames[:, :, 0], frames[:, :, target_index], reconstruction)
        images = torch.stack(panels, dim=1).flatten(0, 1).cpu().float().clamp(0, 1)
        grid = make_grid(images, nrow=len(panels), normalize=True, value_range=(0, 1))
        save_image(grid, self.results_folder / f"{name}.png")
        return grid

    def train_step(self):
        device = next(self.vae.parameters()).device
        steps = int(self.steps.item())
        composition_weight = self.get_third_branch_weight(steps)
        self.vae.train()
        logs = {}

        for _ in range(self.grad_accum_every):
            frames = next(self.dl_iter).to(device, non_blocking=self.pin_memory)
            recon_loss, vq_loss, num_unique_indices, noise_loss, composition_loss = self.vae(frames, step=steps)
            loss = (
                recon_loss
                + self.mse_loss_weight * vq_loss
                + self.noise_loss_weight * noise_loss
            )
            if composition_weight > 0:
                loss = loss + composition_weight * composition_loss
            self.accelerator.backward(loss / self.grad_accum_every)

            # Losses are means across microbatches. Keep the existing sums for weights and usage.
            metrics = {
                "loss": loss.item() / self.grad_accum_every,
                "recon_loss": recon_loss.item() / self.grad_accum_every,
                "vq_loss": vq_loss.item() / self.grad_accum_every,
                "noise_loss": noise_loss.item() / self.grad_accum_every,
                "third_branch_loss": composition_loss.item() / self.grad_accum_every if composition_weight > 0 else 0.,
                "mse_weight": self.mse_loss_weight,
                "noise_weight": self.noise_loss_weight,
                "third_weight": composition_weight,
                "num_unique_indices": num_unique_indices,
            }
            for key, value in metrics.items():
                logs[key] = logs.get(key, 0.) + value

        if self.max_grad_norm is not None:
            self.accelerator.clip_grad_norm_(self.vae.parameters(), self.max_grad_norm)

        self.optim.step()
        self.optim.zero_grad()
        self.print(
            f"[step {steps}] loss={logs['loss']:.6f} reconstruction={logs['recon_loss']:.6f} "
            f"vq={logs['vq_loss']:.6f} degeneration={logs['noise_loss']:.6f} "
            f"composition={logs['third_branch_loss']:.6f} composition_weight={composition_weight:.4f}"
        )
        if self.log_run is not None:
            self.log_run.log(logs)

        if self.is_main and self.use_ema:
            self.ema_vae.update()

        if self.is_main and not (steps % self.save_results_every):
            if self.use_ema:
                self._save_preview(self.ema_vae.ema_model, device, f"{steps}.ema")
            logs["reconstructions"] = self._save_preview(self.accelerator.unwrap_model(self.vae), device, steps)
            self.print(f"{steps}: saving to {self.results_folder}")

        if self.is_main and not (steps % self.save_model_every):
            package = self.model_checkpoint()
            state_dict = package if self.model_config is not None else package["model"]
            model_path = str(self.results_folder / f'vae.{steps}.pt')
            torch.save(state_dict, model_path)

            if self.use_ema:
                ema_state_dict = self.ema_vae.state_dict()
                model_path = str(self.results_folder / f'vae.{steps}.ema.pt')
                torch.save(ema_state_dict, model_path)

            self.print(f'{steps}: saving model to {str(self.results_folder)}')

        self.steps += 1
        return logs

    def train(self, log_fn=noop):
        if self.is_main and self.log_offline:
            import wandb
            self.log_run = wandb.init(
                project="MiDiVLA", name=self.results_folder.name, mode="offline",
                dir=str(self.results_folder),
                config={"learning_rate": self.lr, "batch_size": self.batch_size,
                        "num_train_steps": self.num_train_steps},
            )
        try:
            while self.steps.item() < self.num_train_steps:
                log_fn(self.train_step())
        finally:
            if self.log_run is not None:
                self.log_run.finish()
        self.print("Training complete")
