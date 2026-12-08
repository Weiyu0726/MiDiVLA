"""Multi-scale latent action tokenizer and three-branch reconstruction objective."""

import torch
import torch.nn.functional as F
from torch import nn
from einops import rearrange, pack, repeat
from einops.layers.torch import Rearrange

from laq_model.attention import Transformer, ContinuousPositionBias
from laq_model.multi_scale_vq import MultiScaleVectorQuantizer


def pair(val):
    ret = tuple(val) if isinstance(val, (list, tuple)) else (val, val)
    assert len(ret) == 2
    return ret


def Normalize(num_channels, num_groups):
    return torch.nn.GroupNorm(num_groups=num_groups, num_channels=num_channels, eps=1e-6, affine=True)


class Downsample2x(nn.Module):
    """Downsample by 2x in temporal dimension"""
    def __init__(self, in_channels):
        super().__init__()
        self.conv = torch.nn.Conv2d(in_channels, in_channels, kernel_size=(3,1), stride=(2,1), padding=(1,0))

    def forward(self, x):
        if x.shape[2] == 1:
            return x
        if x.shape[2] == 2:
            conv_1x1 = nn.Conv2d(x.shape[1], x.shape[1], kernel_size=1, stride=(2, 1)).to(x.device)
            return conv_1x1(x)
        return self.conv(x)


class Upsample2x_TF(nn.Module):
    """Upsample by 2x in temporal dimension"""
    def __init__(self, in_channels):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, in_channels, kernel_size=(3, 1), stride=(2, 1), padding=(1,0), output_padding=(1, 0))

    def forward(self, x):
        if x.shape[2] in (1, 2):
            return F.interpolate(x, size=(2 * x.shape[2], x.shape[3]), mode="nearest")
        return self.conv_transpose(x)


class ConvBlock(nn.Module):
    """Residual convolution block used in the checkpoint-compatible convolutional stack."""
    def __init__(self, *, in_channels, num_groups, out_channels=None, dropout=None):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels

        self.norm1 = Normalize(num_channels=in_channels, num_groups=num_groups)
        self.conv1 = torch.nn.Conv2d(in_channels, out_channels, kernel_size=(3,1), stride=(1,1), padding=(1,0))

        self.norm2 = Normalize(num_channels=out_channels, num_groups=num_groups)
        self.dropout = torch.nn.Dropout(dropout) if dropout and dropout > 1e-6 else nn.Identity()
        self.conv2 = torch.nn.Conv2d(out_channels, out_channels, kernel_size=(3,1), stride=(1,1), padding=(1,0))

        if self.in_channels != self.out_channels:
            self.nin_shortcut = torch.nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
        else:
            self.nin_shortcut = nn.Identity()

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x), inplace=True))
        h = self.conv2(self.dropout(F.silu(self.norm2(h), inplace=True)))
        return self.nin_shortcut(x) + h


class LatentActionQuantizationMultiScale(nn.Module):
    def __init__(
        self,
        *,
        dim,
        quant_dim,
        codebook_size,
        image_size,
        patch_size,
        spatial_depth,
        temporal_depth,
        dim_head = 64,
        heads = 8,
        channels = 3,
        attn_dropout = 0.,
        ff_dropout = 0.,
        code_seq_len = 1,
        # Multi-scale VQ parameters
        v_patch_nums = (1, 2, 4),  # Multi-scale patch numbers
        quant_resi = 0.5,
        share_quant_resi = 4,
        using_znorm = True,
        beta = 0.25,
    ):
        """
        Multi-scale Latent Action Quantization model

        Args:
            dim: Feature dimension
            quant_dim: Quantization dimension
            codebook_size: Size of codebook
            image_size: Input image size
            patch_size: Patch size for tokenization
            spatial_depth: Depth of spatial transformer
            temporal_depth: Depth of temporal transformer
            v_patch_nums: Multi-scale patch numbers for VAR-style quantization
            quant_resi: Residual quantization ratio
            share_quant_resi: Number of shared residual layers
            using_znorm: Whether to use cosine similarity instead of L2 distance
            beta: Commitment loss weight
        """

        super().__init__()

        self.code_seq_len = code_seq_len
        self.image_size = pair(image_size)
        self.patch_size = pair(patch_size)
        patch_height, patch_width = self.patch_size
        self.patch_height = patch_height
        self.patch_width = patch_width

        self.spatial_rel_pos_bias = ContinuousPositionBias(dim = dim, heads = heads)

        image_height, image_width = self.image_size
        assert (image_height % patch_height) == 0 and (image_width % patch_width) == 0

        self.to_patch_emb_first_frame = nn.Sequential(
            Rearrange('b c 1 (h p1) (w p2) -> b 1 h w (c p1 p2)', p1 = patch_height, p2 = patch_width),
            nn.LayerNorm(channels * patch_width * patch_height),
            nn.Linear(channels * patch_width * patch_height, dim),
            nn.LayerNorm(dim)
        )

        transformer_kwargs = dict(
            dim = dim,
            dim_head = dim_head,
            heads = heads,
            attn_dropout = attn_dropout,
            ff_dropout = ff_dropout,
            peg = True,
            peg_causal = True,
        )

        transformer_with_action_kwargs = dict(transformer_kwargs, has_cross_attn=True, dim_context=dim)

        # These convolutional blocks are retained in historical checkpoint state dictionaries.
        # The active reconstruction path below encodes and decodes with transformers.
        self.ch = 64  # Base channel number
        self.ch_mult = (2, 4)  # Channel multipliers
        self.z_channels = quant_dim  # Output channels for quantization

        self.conv_in = torch.nn.Conv2d(dim, self.ch, kernel_size=(3,1), stride=(1,1), padding=(1,0))

        self.down_1 = nn.Module()
        self.down_1.block_1 = ConvBlock(in_channels=self.ch, num_groups=1, out_channels=self.ch*self.ch_mult[0], dropout=ff_dropout)
        self.down_1.downsample = Downsample2x(in_channels=self.ch*self.ch_mult[0])
        self.down_1.block_2 = ConvBlock(in_channels=self.ch*self.ch_mult[0], num_groups=1, out_channels=self.ch*self.ch_mult[0], dropout=ff_dropout)

        self.down_2 = nn.Module()
        self.down_2.block_1 = ConvBlock(in_channels=self.ch*self.ch_mult[0], num_groups=1, out_channels=self.ch*self.ch_mult[1], dropout=ff_dropout)
        self.down_2.downsample = Downsample2x(in_channels=self.ch*self.ch_mult[1])
        self.down_2.block_2 = ConvBlock(in_channels=self.ch*self.ch_mult[1], num_groups=1, out_channels=self.ch*self.ch_mult[1], dropout=ff_dropout)

        self.norm_out = Normalize(num_channels=self.ch*self.ch_mult[1], num_groups=1)
        self.conv_out = torch.nn.Conv2d(self.ch*self.ch_mult[1], dim, kernel_size=(3,1), stride=(1,1), padding=(1,0))

        self.norm_in = Normalize(num_channels=dim, num_groups=1)
        self.conv_in_dec = torch.nn.Conv2d(dim, self.ch * self.ch_mult[-1], kernel_size=(3,1), stride=(1,1), padding=(1,0))

        self.up_1 = nn.Module()
        self.up_1.block_1 = ConvBlock(in_channels=self.ch*self.ch_mult[-1], num_groups=1, out_channels=self.ch*self.ch_mult[-1], dropout=ff_dropout)
        self.up_1.upsample = Upsample2x_TF(in_channels=self.ch*self.ch_mult[-1])
        self.up_1.block_2 = ConvBlock(in_channels=self.ch*self.ch_mult[-1], num_groups=1, out_channels=self.ch*self.ch_mult[-2], dropout=ff_dropout)

        self.up_2 = nn.Module()
        self.up_2.block_1 = ConvBlock(in_channels=self.ch*self.ch_mult[-2], num_groups=1, out_channels=self.ch*self.ch_mult[-2], dropout=ff_dropout)
        self.up_2.upsample = Upsample2x_TF(in_channels=self.ch*self.ch_mult[-2])
        self.up_2.block_2 = ConvBlock(in_channels=self.ch*self.ch_mult[-2], num_groups=1, out_channels=self.ch, dropout=ff_dropout)

        self.conv_out_dec = torch.nn.Conv2d(self.ch, dim, kernel_size=(3,1), stride=(1,1), padding=(1,0))

        self.enc_spatial_transformer = Transformer(depth = spatial_depth, **transformer_kwargs)
        self.enc_temporal_transformer = Transformer(depth = temporal_depth, **transformer_kwargs)

        self.vq = MultiScaleVectorQuantizer(
            vocab_size=codebook_size,
            embedding_dim=quant_dim,
            dim=dim,
            using_znorm=using_znorm,
            beta=beta,
            v_patch_nums=v_patch_nums,
            quant_resi=quant_resi,
            share_quant_resi=share_quant_resi,
            code_seq_len=code_seq_len,
            patch_size=self.patch_height,
            image_size=image_height,
        )

        self.dec_spatial_transformer = Transformer(depth = spatial_depth, **transformer_with_action_kwargs)
        self.to_pixels_first_frame = nn.Sequential(
            nn.Linear(dim, channels * self.patch_width * self.patch_height),
            Rearrange('b 1 h w (c p1 p2) -> b c 1 (h p1) (w p2)', p1 = self.patch_height, p2 = self.patch_width)
        )

    @property
    def action_token_hw(self):
        if self.code_seq_len in (1, 3, 5, 6, 7):
            return self.code_seq_len, self.code_seq_len
        if self.code_seq_len in (4, 16):
            downsample = 2 if self.code_seq_len == 4 else 4
            side = self.patch_height_width[0] // downsample
            return side, side
        raise ValueError(f"Unsupported code_seq_len: {self.code_seq_len}")

    @property
    def patch_height_width(self):
        height, width = self.image_size
        return height // self.patch_height, width // self.patch_width

    def encode(self, tokens):
        b = tokens.shape[0]
        h, w = self.patch_height_width

        video_shape = tuple(tokens.shape[:-1])

        tokens = rearrange(tokens, 'b t h w d -> (b t) (h w) d')

        attn_bias = self.spatial_rel_pos_bias(h, w, device = tokens.device)

        tokens = self.enc_spatial_transformer(tokens, attn_bias = attn_bias, video_shape = video_shape)

        tokens = rearrange(tokens, '(b t) (h w) d -> (b h w) t d', b=b, h=h, w=w)

        tokens = self.enc_temporal_transformer(tokens, video_shape = video_shape)

        tokens = rearrange(tokens, '(b h w) t d -> b t h w d', b = b, h = h, w = w)

        return tokens[:, :1], tokens[:, 1:]

    def decode(
        self,
        tokens,
        actions,
    ):
        """Decode context patches conditioned on a grid of quantized transition features."""
        b = tokens.shape[0]
        h, w = self.patch_height_width

        if tokens.ndim == 3:
            tokens = rearrange(tokens, 'b (t h w) d -> b t h w d', h = h, w = w)

        video_shape = tuple(tokens.shape[:-1])

        tokens = rearrange(tokens, 'b t h w d -> (b t) (h w) d')
        actions = rearrange(actions, 'b t h w d -> (b t) (h w) d')

        attn_bias = self.spatial_rel_pos_bias(h, w, device = tokens.device)

        tokens = self.dec_spatial_transformer(tokens, attn_bias = attn_bias, video_shape = video_shape, context=actions)

        tokens = rearrange(tokens, '(b t) (h w) d -> b t h w d', b = b, h = h , w = w)

        return self.to_pixels_first_frame(tokens)

    def _transition_tokens(self, before_patches, after_patches):
        before, after = self.encode(torch.cat((before_patches, after_patches), dim=1))
        before, _ = pack([before], "b * d")
        after, _ = pack([after], "b * d")
        return before, after

    def _decode_transition(self, context, quantized):
        height, width = self.action_token_hw
        actions = rearrange(quantized, "b (h w) d -> b 1 h w d", h=height, w=width)
        return self.decode(context, actions)

    @staticmethod
    def _frame_loss(target, prediction, mask, frame_index):
        if mask is None:
            return F.mse_loss(target, prediction)
        loss = F.mse_loss(target, prediction, reduction="none")
        valid = repeat(mask[:, frame_index:frame_index + 1], "b t -> b c t", c=target.shape[1])
        return loss[valid].mean()

    def forward(
        self, video, step=0, mask=None, return_recons_only=False, return_only_codebook_ids=False,
    ):
        assert video.ndim in (4, 5)
        if video.ndim == 4:
            assert mask is None
            video = video.unsqueeze(2)

        frame_count = video.shape[2]
        assert tuple(video.shape[-2:]) == self.image_size
        assert mask is None or mask.shape[-1] == frame_count

        frame_a = video[:, :, :1]
        frame_b = video[:, :, 1:2] if frame_count > 1 else frame_a
        frame_c = video[:, :, 2:3] if frame_count > 2 else frame_b

        patches_a = self.to_patch_emb_first_frame(frame_a)
        patches_b = self.to_patch_emb_first_frame(frame_b)
        patches_c = self.to_patch_emb_first_frame(frame_c)
        before_ab, after_ab = self._transition_tokens(patches_a, patches_b)
        before_bc, after_bc = self._transition_tokens(patches_b, patches_c)
        clean, _, _, indices, _, vq_loss, perturbed, composed = self.vq(
            before_ab, after_ab, before_bc, after_bc, ret_usages=True
        )

        if step < 5000 and step % 100 == 0 and step != 0:
            self.vq.replace_unused_codebooks(100)
        if return_only_codebook_ids:
            return indices

        context = patches_a.detach()
        prediction_b = self._decode_transition(context, clean)
        prediction_a = self._decode_transition(context, perturbed)
        prediction_c = self._decode_transition(context, composed)
        if return_recons_only:
            return prediction_b.squeeze(2)

        reconstruction_loss = self._frame_loss(frame_b, prediction_b, mask, 1 if frame_count > 1 else 0)
        degeneration_loss = self._frame_loss(frame_a, prediction_a, mask, 0)
        composition_loss = self._frame_loss(frame_c, prediction_c, mask, 2 if frame_count > 2 else 1)
        return reconstruction_loss, vq_loss, indices.unique().numel(), degeneration_loss, composition_loss

    def _encode_pair(self, video):
        if video.ndim != 5 or video.shape[2] != 2 or tuple(video.shape[-2:]) != self.image_size:
            raise ValueError(f"Expected a pair [B, C, 2, {self.image_size[0]}, {self.image_size[1]}]")
        first_patches = self.to_patch_emb_first_frame(video[:, :, :1])
        second_patches = self.to_patch_emb_first_frame(video[:, :, 1:2])
        first, second = self._transition_tokens(first_patches, second_patches)
        projected, ids_by_scale = self.vq.quantize_pair(first, second)
        return first_patches, projected, ids_by_scale

    @torch.inference_mode()
    def encode_pair_ids(self, video):
        """Return ordered S1, S2, ... integer tensors of shape [B, side**2]."""
        _, _, ids_by_scale = self._encode_pair(video)
        return ids_by_scale

    @torch.inference_mode()
    def reconstruct_pair(self, video):
        """Reconstruct the second frame from the first and the full residual hierarchy."""
        first_patches, projected, ids_by_scale = self._encode_pair(video)
        return self._decode_transition(first_patches, projected)[:, :, 0], ids_by_scale

    def inference(self, video, *, return_only_codebook_ids=False):
        """Convenience API for two-frame inference using every residual scale."""
        if return_only_codebook_ids:
            return torch.cat(list(self.encode_pair_ids(video).values()), dim=1)
        reconstructed, _ = self.reconstruct_pair(video)
        return reconstructed
