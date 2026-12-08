"""Coarse-to-fine residual vector quantization adapted from CARP."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class MultiScaleVectorQuantizer(nn.Module):
    def __init__(
        self,
        vocab_size=512,
        embedding_dim=32,
        dim=1024,  # LAQ feature dimension
        using_znorm=True,
        beta: float = 0.25,
        v_patch_nums=(1, 2, 4),  # multi-scale patch numbers
        quant_resi=0.5,
        share_quant_resi=4,
        code_seq_len=4,
        patch_size=32,
        image_size=256,
        device=None
    ):
        super().__init__()

        # Basic parameters
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.dim = dim
        self.using_znorm = using_znorm
        self.beta = beta
        if isinstance(v_patch_nums, int):
            v_patch_nums = (v_patch_nums,)
        else:
            v_patch_nums = tuple(v_patch_nums)

        self.v_patch_nums = v_patch_nums
        self.code_seq_len = code_seq_len
        self.patch_size = patch_size
        self.image_size = image_size
        self.degeneration_scale_index = 0
        self.degeneration_noise_ratio = 0.95

        # Project input features to embedding dimension
        self.project_in = nn.Linear(dim, embedding_dim)
        self.project_out = nn.Linear(embedding_dim, dim)

        self.quant_resi_ratio = quant_resi

        def residual_layer():
            return Phi(embedding_dim, quant_resi) if abs(quant_resi) > 1e-6 else nn.Identity()

        if share_quant_resi == 0:
            self.quant_resi = PhiNonShared([residual_layer() for _ in self.v_patch_nums])
        elif share_quant_resi == 1:
            self.quant_resi = PhiShared(residual_layer())
        else:
            layers = nn.ModuleList([residual_layer() for _ in range(share_quant_resi)])
            self.quant_resi = PhiPartiallyShared(layers)

        # Codebook usage tracking
        self.register_buffer('ema_vocab_hit_SV', torch.full((len(self.v_patch_nums), self.vocab_size), fill_value=0.0))
        self.register_buffer('ema_vocab_hit_V', torch.full((self.vocab_size,), fill_value=0.0))
        self.record_hit = 0

        # Codebook embedding
        self.embedding = nn.Embedding(self.vocab_size, self.embedding_dim)

        # The first convolution always uses a 3×3 kernel with padding 1.
        # The second convolution determines the checkpoint's output grid.
        conv_geometry = {
            # code_seq_len: (first stride, second kernel, second stride, second padding)
            1: (2, 4, 1, 0),
            3: (2, 2, 1, 0),
            4: (2, 3, 1, 1),
            5: (1, 4, 1, 0),
            6: (1, 3, 1, 0),
            7: (1, 4, 1, 1),
            16: (2, 3, 2, 1),
        }
        if code_seq_len not in conv_geometry:
            raise ValueError(f"Unsupported code_seq_len: {code_seq_len}")
        first_stride, kernel, stride, padding = conv_geometry[code_seq_len]
        self.cnn_encoder = nn.Sequential(
            nn.Conv2d(embedding_dim, embedding_dim, 3, stride=first_stride, padding=1),
            nn.ReLU(),
            nn.Conv2d(embedding_dim, embedding_dim, kernel, stride=stride, padding=padding),
        )

    @property
    def encoded_spatial_size(self):
        if self.code_seq_len == 16:
            return 2
        if self.code_seq_len in (1, 3, 4, 5, 6, 7):
            return self.code_seq_len
        raise ValueError(f"Unsupported code_seq_len: {self.code_seq_len}")

    def encode_spatial(self, input_data, batch_size):
        """Project patch tokens to the spatial grid used for residual quantization."""
        patches = self.project_in(input_data).permute(0, 2, 1).contiguous()
        side = int(self.image_size / self.patch_size)
        return self.cnn_encoder(patches.reshape(batch_size, self.embedding_dim, side, side))

    def _quant_resi_layer(self, scale_index, num_scales):
        denom = max(num_scales - 1, 1)
        return self.quant_resi[scale_index / denom]

    def _flatten_scale_input(self, feature_map, patch_num, scale_index, num_scales):
        if scale_index != num_scales - 1:
            return F.interpolate(feature_map, size=(patch_num, patch_num), mode='area').permute(0, 2, 3, 1).reshape(-1, feature_map.shape[1])

        return feature_map.permute(0, 2, 3, 1).reshape(-1, feature_map.shape[1])

    def _nearest_code_indices(self, flattened_features):
        codebook = self.embedding.weight.detach()

        if self.using_znorm:
            flattened_features = F.normalize(flattened_features, dim=-1)
            return torch.argmax(flattened_features @ F.normalize(codebook.T, dim=0), dim=1)

        d_no_grad = torch.sum(flattened_features.square(), dim=1, keepdim=True) + torch.sum(codebook.square(), dim=1, keepdim=False)
        d_no_grad.addmm_(flattened_features, codebook.T, alpha=-2, beta=1)
        return torch.argmin(d_no_grad, dim=1)

    def _quantize_scale(self, feature_map, *, batch_size, height, width, patch_num, scale_index, num_scales):
        idx_N = self._nearest_code_indices(self._flatten_scale_input(feature_map, patch_num, scale_index, num_scales))
        idx_Bhw = idx_N.view(batch_size, patch_num, patch_num)
        token_embeddings = self.embedding(idx_Bhw)

        if scale_index != num_scales - 1:
            quantized = F.interpolate(token_embeddings.permute(0, 3, 1, 2), size=(height, width), mode='bicubic').contiguous()
        else:
            quantized = token_embeddings.permute(0, 3, 1, 2).contiguous()

        quantized = self._quant_resi_layer(scale_index, num_scales)(quantized)
        token_embeddings_flat = token_embeddings.view(batch_size, patch_num * patch_num, self.embedding_dim)

        return idx_N, quantized, token_embeddings_flat

    def _project_quantized(self, quantized_feature, source_feature):
        source_no_grad = source_feature.detach()
        # The straight-through estimator sends decoder gradients to the encoded transition.
        quantized_feature = (quantized_feature.detach() - source_no_grad).add(source_feature)
        quantized_flat = quantized_feature.permute(0, 2, 3, 1).reshape(source_feature.shape[0], -1, self.embedding_dim)
        return self.project_out(quantized_flat)

    def forward(
        self,
        input_data_12_first,
        input_data_12_second,
        input_data_23_first = None,
        input_data_23_second = None,
        ret_usages = False
    ):
        """Multi-scale vector quantization for main, noisy, and third branches."""
        batch_size = input_data_12_first.shape[0]

        first_encoded_12 = self.encode_spatial(input_data_12_first, batch_size)
        second_encoded_12 = self.encode_spatial(input_data_12_second, batch_size)

        if input_data_23_first is None or input_data_23_second is None:
            first_encoded_23 = second_encoded_12
            second_encoded_23 = second_encoded_12
        else:
            first_encoded_23 = self.encode_spatial(input_data_23_first, batch_size)
            second_encoded_23 = self.encode_spatial(input_data_23_second, batch_size)

        features_ab = (second_encoded_12 - first_encoded_12).float()
        features_bc = (second_encoded_23 - first_encoded_23).float()
        num_scales = len(self.v_patch_nums)

        # A → B: the full code reconstructs B, with a VQ loss at every scale.
        with torch.autocast(device_type=features_ab.device.type, enabled=False):
            mean_vq_loss = 0.0
            code_counts = torch.zeros(self.vocab_size, dtype=torch.float, device=features_ab.device)
            clean = torch.zeros_like(features_ab)
            all_indices = []
            all_layer_tokens = []
            for index, (ids, contribution, embeddings) in enumerate(self._residual_steps(features_ab)):
                clean = clean + contribution
                all_indices.append(ids.reshape(batch_size, -1))
                all_layer_tokens.append(embeddings)

                counts = ids.bincount(minlength=self.vocab_size).float()
                code_counts.add_(counts)
                if self.training:
                    self._update_code_usage(index, counts)

                commitment = F.mse_loss(clean.detach(), features_ab).mul_(self.beta)
                mean_vq_loss += commitment + F.mse_loss(clean, features_ab.detach())
            mean_vq_loss *= 1. / num_scales
        quantized_output = self._project_quantized(clean, features_ab)

        # Degeneration: perturb the selected input before lookup, then propagate its residual.
        perturbed = torch.zeros_like(features_ab)
        noisy_steps = self._residual_steps(features_ab, perturb_at=self.degeneration_scale_index)
        for _, contribution, _ in noisy_steps:
            perturbed = perturbed + contribution
        quantized_noisy_output = self._project_quantized(perturbed, features_ab)

        # Composition: B → C contributes only S1. All finer residuals come from A → B.
        composed = torch.zeros_like(features_ab)
        for index, (_, contribution, _) in enumerate(self._residual_steps(features_ab)):
            if index == 0:
                _, coarse_bc, _ = next(self._residual_steps(features_bc))
                contribution = contribution + coarse_bc
            composed = composed + contribution
        quantized_third_output = self._project_quantized(composed, features_ab + features_bc)

        if ret_usages:
            margin = batch_size * (features_ab.numel() / features_ab.shape[1]) / self.vocab_size * 0.08
            usages = [(self.ema_vocab_hit_SV[si] >= margin).float().mean().item() * 100 for si in range(len(self.v_patch_nums))]
            usages.append((self.ema_vocab_hit_V >= margin).float().mean().item() * 100)
        else:
            usages = None

        avg_probs = code_counts / code_counts.sum()
        perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-12)))

        final_indices = torch.cat(all_indices, dim=1)
        all_layer_tokens = torch.cat(all_layer_tokens, dim=1)

        return quantized_output, perplexity, usages, final_indices, all_layer_tokens, mean_vq_loss, quantized_noisy_output, quantized_third_output

    def _update_code_usage(self, scale_index, counts):
        scale_hits = self.ema_vocab_hit_SV[scale_index]
        if self.record_hit == 0:
            scale_hits.copy_(counts)
            self.ema_vocab_hit_V.copy_(counts)
        else:
            if self.record_hit < 100:
                decay, weight = 0.9, 0.1
            else:
                decay, weight = 0.99, 0.01
            weighted_counts = counts.mul(weight)
            scale_hits.mul_(decay).add_(weighted_counts)
            self.ema_vocab_hit_V.mul_(decay).add_(weighted_counts)
        self.record_hit += 1

    def _residual_steps(self, features, *, perturb_at=None):
        """Yield the assignments and contributions in the trained coarse-to-fine order."""
        residual = features.detach()
        batch, _, height, width = residual.shape
        if (height, width) != (self.v_patch_nums[-1],) * 2:
            raise ValueError("The final grid must match the quantizer's spatial feature map")
        for index, side in enumerate(self.v_patch_nums):
            scale_input = residual
            if index == perturb_at:
                noise = torch.randn_like(residual)
                ratio = self.degeneration_noise_ratio
                scale_input = residual * (1.0 - ratio) + noise * ratio
            ids, contribution, embeddings = self._quantize_scale(
                scale_input, batch_size=batch, height=height, width=width,
                patch_num=side, scale_index=index, num_scales=len(self.v_patch_nums),
            )
            yield ids, contribution, embeddings
            residual = residual - contribution

    @torch.inference_mode()
    def quantize_pair(self, first_tokens, second_tokens):
        """Return the clean projected transition and discrete IDs for every scale."""
        batch = first_tokens.shape[0]
        features = (self.encode_spatial(second_tokens, batch)
                    - self.encode_spatial(first_tokens, batch)).float()
        quantized = torch.zeros_like(features)
        ids_by_scale = {}
        with torch.autocast(device_type=features.device.type, enabled=False):
            for index, (ids, contribution, _) in enumerate(self._residual_steps(features), 1):
                ids_by_scale[f"S{index}"] = ids.reshape(batch, -1)
                quantized = quantized + contribution
        return self._project_quantized(quantized, features), ids_by_scale

    def replace_unused_codebooks(self, num_batches):
        """Reseed infrequent entries from active ones and restart the usage counters."""
        with torch.no_grad():
            threshold = getattr(self, 'discarding_threshold', 0.01)
            eps = getattr(self, 'eps', 1e-6)

            unused_indices = torch.where((self.ema_vocab_hit_V / num_batches) < threshold)[0]
            used_indices = torch.where((self.ema_vocab_hit_V / num_batches) >= threshold)[0]

            unused_count = unused_indices.shape[0]
            used_count = used_indices.shape[0]

            if used_count == 0:
                self.embedding.weight.data += eps * torch.randn_like(self.embedding.weight.data)
            else:
                used = self.embedding.weight.data[used_indices].clone()
                if used_count < unused_count:
                    used_codebooks = used.repeat(int((unused_count / (used_count + eps)) + 1), 1)
                    used_codebooks = used_codebooks[torch.randperm(used_codebooks.shape[0])]
                else:
                    used_codebooks = used

                self.embedding.weight.data[unused_indices] *= 0
                self.embedding.weight.data[unused_indices] += used_codebooks[range(unused_count)] + eps * torch.randn(
                    (unused_count, self.embedding_dim), device=self.embedding.weight.device)

            self.ema_vocab_hit_V.zero_()
            self.ema_vocab_hit_SV.zero_()
            self.record_hit = 0


# Residual quantization helper classes (from CARP)
class Phi(nn.Conv2d):
    def __init__(self, embed_dim, quant_resi):
        ks = 3
        super().__init__(in_channels=embed_dim, out_channels=embed_dim, kernel_size=ks, stride=1, padding=ks//2)
        self.resi_ratio = abs(quant_resi)

    def forward(self, h_BChw):
        return h_BChw.mul(1-self.resi_ratio) + super().forward(h_BChw).mul_(self.resi_ratio)


class PhiShared(nn.Module):
    def __init__(self, qresi: Phi):
        super().__init__()
        self.qresi: Phi = qresi

    def __getitem__(self, _) -> Phi:
        return self.qresi


class PhiPartiallyShared(nn.Module):
    def __init__(self, qresi_ls: nn.ModuleList):
        super().__init__()
        self.qresi_ls = qresi_ls
        K = len(qresi_ls)
        self.ticks = np.linspace(1/3/K, 1-1/3/K, K) if K == 4 else np.linspace(1/2/K, 1-1/2/K, K)

    def __getitem__(self, at_from_0_to_1: float) -> Phi:
        return self.qresi_ls[np.argmin(np.abs(self.ticks - at_from_0_to_1)).item()]

    def extra_repr(self) -> str:
        return f'ticks={self.ticks}'


class PhiNonShared(nn.ModuleList):
    def __init__(self, qresi):
        super().__init__(qresi)

    def __getitem__(self, idx):
        if isinstance(idx, float):
            # Convert float index to integer
            idx = int(idx * (len(self) - 1))
        return super().__getitem__(idx)
