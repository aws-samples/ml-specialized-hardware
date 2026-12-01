# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""SigLIP vision encoder and pixel-shuffle connector for SmolVLM2.

SmolVLM2-256M uses a plain SigLIP-base tower (``use_base_siglip: true``): 12
pre-norm blocks, full bidirectional attention, LayerNorm and biases throughout,
and a learned position embedding. There is no attention-pooling head and no
perceiver resampler (``use_resampler: false``), so the tower ends at
``post_layernorm``.

Submodule names deliberately match the HuggingFace checkpoint
(``q_proj``/``fc1``/``layer_norm1``/...). The vision tower is a self-contained
subtree with no torchtitan-side equivalent to align to, and matching upstream
keeps :class:`SmolVLM2StateDictAdapter` a pure prefix rename.

Two deviations from HuggingFace, both required to keep shapes static for the
AWS Trainium (Neuron) compiler:

* **Patches, not pixels.** The dataloader hands us pre-patchified tensors of
  shape ``(num_images, 1024, 768)`` rather than ``(num_images, 3, 512, 512)``,
  so the patch embedding is a ``Linear`` over ``3*16*16`` inputs instead of a
  ``Conv2d``. These are the same operation; the adapter reshapes the
  ``[768, 3, 16, 16]`` kernel to ``[768, 768]``.
* **Block-ordered patches.** ``vision_to_patches`` emits patches grouped so that
  each ``4x4`` spatial block is contiguous, not in raster order. Attention is
  permutation-equivariant once positions are correct, so we permute the position
  embedding to match (see ``_block_to_raster``) instead of reordering patches.
  The block order is what makes the connector a pure reshape.
"""

from dataclasses import dataclass, field

import torch
import torch.nn as nn

from torchtitan.models.common.attention import ScaledDotProductAttention
from torchtitan.models.common import Embedding, Linear
from torchtitan.models.common.nn_modules import GELU, LayerNorm
from torchtitan.protocols.module import Module, ModuleList


def _block_to_raster(grid: int, merge: int) -> torch.Tensor:
    """Map block-ordered patch index to raster position index.

    ``vision_to_patches`` emits patches in ``(block_row, block_col, row_in_block,
    col_in_block)`` order. Element ``i`` of the returned tensor is the raster
    index (``row * grid + col``) of the patch that sits at block-order slot
    ``i``, so ``position_embedding.weight[perm]`` lines positions up with
    patches.

    Args:
        grid: Patches per side of the full image (32 for 512px at patch 16).
        merge: Patches per side of one merge block (4 for pixel shuffle 4).

    Returns:
        Long tensor of shape ``(grid * grid,)``.
    """
    blocks = grid // merge
    # Index arithmetic over (bh, bw, m, n), matching the einops pattern
    # "(t bh bw m n)" used by vision_to_patches.
    bh = torch.arange(blocks).view(blocks, 1, 1, 1)
    bw = torch.arange(blocks).view(1, blocks, 1, 1)
    m = torch.arange(merge).view(1, 1, merge, 1)
    n = torch.arange(merge).view(1, 1, 1, merge)
    row = bh * merge + m
    col = bw * merge + n
    return (row * grid + col).reshape(-1)


class SigLIPAttention(Module):
    """Bidirectional multi-head self-attention over image patches.

    Uses :class:`ScaledDotProductAttention` with ``is_causal=False``. On Neuron
    this reaches the fused NKI kernel through the overrideable SDPA backend, the
    same path the text decoder uses.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        n_heads: int
        q_proj: Linear.Config
        k_proj: Linear.Config
        v_proj: Linear.Config
        out_proj: Linear.Config
        inner_attention: ScaledDotProductAttention.Config = field(
            default_factory=ScaledDotProductAttention.Config
        )

    def __init__(self, config: Config) -> None:
        super().__init__()
        if config.dim % config.n_heads != 0:
            raise ValueError(
                f"dim ({config.dim}) must be divisible by n_heads ({config.n_heads})."
            )
        self.n_heads = config.n_heads
        self.head_dim = config.dim // config.n_heads
        self.q_proj = config.q_proj.build()
        self.k_proj = config.k_proj.build()
        self.v_proj = config.v_proj.build()
        self.out_proj = config.out_proj.build()
        self.inner_attention = config.inner_attention.build()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x of shape ``(batch, seq, dim)``. Returns the same shape."""
        bs, seq, _ = x.shape
        shape = (bs, seq, self.n_heads, self.head_dim)
        q = self.q_proj(x).view(shape)
        k = self.k_proj(x).view(shape)
        v = self.v_proj(x).view(shape)
        # inner_attention takes and returns (bs, seq, heads, head_dim).
        out = self.inner_attention(q, k, v, is_causal=False)
        return self.out_proj(out.reshape(bs, seq, -1))


class SigLIPMLP(Module):
    """Two-layer feed-forward block with GELU, as in SigLIP."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        fc1: Linear.Config
        fc2: Linear.Config
        act: GELU.Config = field(
            default_factory=lambda: GELU.Config(approximate="tanh")
        )

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.fc1 = config.fc1.build()
        self.act = config.act.build()
        self.fc2 = config.fc2.build()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class SigLIPBlock(Module):
    """Pre-norm transformer block: attention then MLP, both residual."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        layer_norm1: LayerNorm.Config
        self_attn: SigLIPAttention.Config
        layer_norm2: LayerNorm.Config
        mlp: SigLIPMLP.Config

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.layer_norm1 = config.layer_norm1.build()
        self.self_attn = config.self_attn.build()
        self.layer_norm2 = config.layer_norm2.build()
        self.mlp = config.mlp.build()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.layer_norm1(x))
        return x + self.mlp(self.layer_norm2(x))


class SigLIPVisionEncoder(Module):
    """SigLIP tower plus the SmolVLM pixel-shuffle connector.

    Consumes pre-patchified images and returns one embedding per vision token in
    the text decoder's hidden size::

        (num_images, grid*grid, patch_dim) -> (num_images, n_vision_tokens, text_dim)

    For SmolVLM2-256M at 512px: ``(N, 1024, 768) -> (N, 64, 576)``.

    The connector is a reshape rather than an explicit shuffle: because patches
    arrive with each ``merge x merge`` block contiguous, grouping every
    ``merge**2 = 16`` consecutive tokens is exactly SmolVLM's pixel shuffle, and
    ``16 * 768 = 12288`` is the projection's input width.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        """Vision hidden size (768)."""

        n_heads: int
        """Attention heads in the vision tower (12)."""

        grid_size: int
        """Patches per image side (32 for a 512px image at patch size 16)."""

        merge_size: int
        """Pixel-shuffle factor (4). Must divide ``grid_size``."""

        patch_embedding: Linear.Config
        position_embedding: Embedding.Config
        layers: list
        """list[SigLIPBlock.Config], one per encoder layer."""

        post_layernorm: LayerNorm.Config
        modality_projection: Linear.Config
        """Connector: ``dim * merge_size**2`` -> text decoder ``dim``."""

    def __init__(self, config: Config) -> None:
        super().__init__()
        if config.grid_size % config.merge_size != 0:
            raise ValueError(
                f"merge_size ({config.merge_size}) must divide "
                f"grid_size ({config.grid_size})."
            )
        self.grid_size = config.grid_size
        self.merge_size = config.merge_size
        self.n_patches = config.grid_size**2
        self.n_vision_tokens = self.n_patches // config.merge_size**2

        self.patch_embedding = config.patch_embedding.build()
        self.position_embedding = config.position_embedding.build()
        self.layers = ModuleList([layer.build() for layer in config.layers])
        self.post_layernorm = config.post_layernorm.build()
        self.modality_projection = config.modality_projection.build()

        # Non-persistent: derived from grid_size/merge_size, not a checkpoint
        # value, so it must not appear in the state dict.
        self.register_buffer(
            "position_ids",
            _block_to_raster(config.grid_size, config.merge_size),
            persistent=False,
        )

    def _init_self_buffers(
        self, buffer_device: torch.device | None = None
    ) -> None:
        self.position_ids = _block_to_raster(self.grid_size, self.merge_size).to(
            buffer_device if buffer_device is not None else self.position_ids.device
        )

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """Encode patchified images into text-space vision embeddings.

        Args:
            patches: ``(num_images, n_patches, patch_dim)`` normalized patches in
                block order, as produced by ``vision_to_patches``.

        Returns:
            ``(num_images, n_vision_tokens, text_dim)``
        """
        x = self.patch_embedding(patches)
        x = x + self.position_embedding(self.position_ids)
        for layer in self.layers:
            x = layer(x)
        x = self.post_layernorm(x)
        # Pixel shuffle: fold each contiguous merge block into the feature dim.
        n_images = x.shape[0]
        x = x.reshape(n_images, self.n_vision_tokens, -1)
        return self.modality_projection(x)
