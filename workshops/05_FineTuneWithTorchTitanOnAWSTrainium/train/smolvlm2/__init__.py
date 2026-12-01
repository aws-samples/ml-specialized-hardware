# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""SmolVLM2 model registry.

Mirrors ``HuggingFaceTB/SmolVLM2-256M-Video-Instruct``. Only the image path is
built: video would need a temporal patch size > 1 and a frame sampler, neither of
which the multimodal dataloader emits here.

Fixed geometry, because AWS Trainium compiles one graph per shape: images are
512x512, giving a 32x32 patch grid and, after the 4x pixel shuffle, exactly 64
vision tokens per image.
"""

import os
from collections.abc import Callable
from functools import partial

import torch.nn as nn

from torchtitan.distributed.pipeline_parallel import pipeline_llm
from torchtitan.models.common import CosSinRoPE, Embedding, Linear, RMSNorm
from torchtitan.models.common.attention import ScaledDotProductAttention
from torchtitan.models.common.config_utils import (
    get_attention_config,
    make_ffn_config,
    make_gqa_config,
)
from torchtitan.models.common.nn_modules import GELU, LayerNorm
from torchtitan.models.common.param_init import depth_scaled_std
from torchtitan.models.llama3.model import Llama3TransformerBlock
from torchtitan.models.utils import validate_converter_order
from torchtitan.protocols.model import ModelConfigConverter
from torchtitan.protocols.model_spec import ModelSpec

from .model import SmolVLM2Model
from .parallelize import parallelize_smolvlm2
from .state_dict_adapter import SmolVLM2StateDictAdapter
from .vision_encoder import (
    SigLIPAttention,
    SigLIPBlock,
    SigLIPMLP,
    SigLIPVisionEncoder,
)


def _inner_attention(attn_backend: str):
    """Attention inner config, building sdpa directly.

    Upstream ``get_attention_config`` rejects ``sdpa`` for language models
    (positions are always available), but sdpa is the only backend that runs on
    AWS Trainium (flex/flex_flash compile their mask through inductor, which has no
    ``neuron`` scheduling backend; varlen recompiles per step). Build
    ``ScaledDotProductAttention.Config()`` directly for sdpa and defer to the
    upstream mapping for any other backend.
    """
    if attn_backend == "sdpa":
        return ScaledDotProductAttention.Config()
    return get_attention_config(attn_backend)


__all__ = [
    "parallelize_smolvlm2",
    "SmolVLM2Model",
    "smolvlm2_configs",
    "SMOLVLM2_SPECIAL_TOKENS",
    "SPLIT_GRID",
    "TILES_PER_IMAGE",
]

# SmolVLM brackets an image with the same marker on both sides, and has no
# dedicated video token: video is fed as a sequence of images. A reserved token
# stands in for the required video_token so the placeholder ids stay distinct.
SMOLVLM2_SPECIAL_TOKENS = {
    "image_token": "<image>",
    "video_token": "<|reserved_special_token_0|>",
    "vision_start_token": "<fake_token_around_image>",
    "vision_end_token": "<fake_token_around_image>",
    "pad_token": "<|im_end|>",
}

# 512px images at patch 16 with a 4x pixel shuffle: a 32x32 patch grid becomes
# 8x8 = 64 vision tokens.
IMAGE_SIZE = 512
PATCH_SIZE = 16
MERGE_SIZE = 4

# ``do_image_splitting`` in the HF preprocessor config: the checkpoint was tuned
# on sub-tiles of a larger copy of the image plus a downscaled view of the whole
# thing, each tile encoded separately. HF picks the tile count from the source
# resolution (up to 4x4); a constant 2x2 gives every batch the same vision shape,
# which Trainium needs, at 5 * 64 = 320 vision tokens per image.
#
# Overridable because the vision tower is 77.2% of forward FLOPs, so the tile
# count is the largest throughput lever available -- but it changes what the model
# sees, so a variant must be judged on loss, not tps. Note the grid only spans
# ``grid**2 + 1`` tiles, i.e. 2 / 5 / 10 / 17: there is no 2-tile configuration.
SPLIT_GRID = int(os.getenv("SMOLVLM2_SPLIT_GRID", "2"))
# 1 means a single tile and *no* thumbnail -- ``process_image_tiles`` short-circuits
# to plain ``process_image``, so the ``grid**2 + 1`` formula does not apply there.
TILES_PER_IMAGE = SPLIT_GRID**2 + 1 if SPLIT_GRID > 1 else 1

# initializer_range from the HF text config. Only used when training from
# scratch; a fine-tune overwrites every parameter from the checkpoint.
_INIT_STD = 0.041666666666666664

_LINEAR_INIT = {
    "weight": partial(nn.init.trunc_normal_, std=_INIT_STD),
    "bias": nn.init.zeros_,
}
_NORM_INIT = {"weight": nn.init.ones_, "bias": nn.init.zeros_}
_EMBEDDING_INIT = {"weight": partial(nn.init.normal_, std=_INIT_STD)}


def _output_linear_init(dim: int) -> dict[str, Callable]:
    s = dim**-0.5
    return {
        "weight": partial(nn.init.trunc_normal_, std=s, a=-3 * s, b=3 * s),
        "bias": nn.init.zeros_,
    }


def _depth_init(layer_id: int) -> dict[str, Callable]:
    return {
        "weight": partial(
            nn.init.trunc_normal_, std=depth_scaled_std(_INIT_STD, layer_id)
        ),
        "bias": nn.init.zeros_,
    }


def _build_text_layers(
    *,
    n_layers: int,
    dim: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    hidden_dim: int,
    max_seq_len: int,
    rope_theta: float,
    norm_eps: float,
    attn_backend: str,
) -> list[Llama3TransformerBlock.Config]:
    """Build the text decoder's per-layer configs.

    The decoder is llama3-shaped (pre-norm RMSNorm, GQA + RoPE, SwiGLU), so it
    reuses ``Llama3TransformerBlock`` rather than defining a near-identical block.
    It differs from llama3 only in using :class:`CosSinRoPE`: SmolVLM2 sets
    ``rope_interleaved: false``, which is the ``rotate_half`` convention. That
    also keeps the checkpoint conversion permutation-free and, incidentally,
    keeps RoPE out of complex dtypes, which neuronx-cc cannot compile.
    """
    inner_attention = _inner_attention(attn_backend)
    rope = CosSinRoPE.Config(
        dim=head_dim,
        max_seq_len=max_seq_len,
        theta=rope_theta,
    )
    return [
        Llama3TransformerBlock.Config(
            attention_norm=RMSNorm.Config(
                normalized_shape=dim, eps=norm_eps, param_init=_NORM_INIT
            ),
            ffn_norm=RMSNorm.Config(
                normalized_shape=dim, eps=norm_eps, param_init=_NORM_INIT
            ),
            attention=make_gqa_config(
                dim=dim,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                wqkv_param_init=_LINEAR_INIT,
                wo_param_init=_depth_init(layer_id),
                inner_attention=inner_attention,
                rope=rope,
            ),
            feed_forward=make_ffn_config(
                dim=dim,
                hidden_dim=hidden_dim,
                w1_param_init=_LINEAR_INIT,
                w2w3_param_init=_depth_init(layer_id),
            ),
        )
        for layer_id in range(n_layers)
    ]


def _build_vision_encoder(
    *,
    n_layers: int,
    dim: int,
    n_heads: int,
    hidden_dim: int,
    image_size: int,
    patch_size: int,
    merge_size: int,
    text_dim: int,
    norm_eps: float,
    attn_backend: str,
) -> SigLIPVisionEncoder.Config:
    """Build the SigLIP tower and the pixel-shuffle connector."""
    grid_size = image_size // patch_size
    # (channels, patch_h, patch_w), matching vision_to_patches' feature order.
    patch_dim = 3 * patch_size * patch_size

    def _projection(in_features: int, out_features: int) -> Linear.Config:
        return Linear.Config(
            in_features=in_features,
            out_features=out_features,
            bias=True,
            param_init=_LINEAR_INIT,
        )

    def _norm() -> LayerNorm.Config:
        return LayerNorm.Config(
            normalized_shape=dim, eps=norm_eps, param_init=_NORM_INIT
        )

    return SigLIPVisionEncoder.Config(
        dim=dim,
        n_heads=n_heads,
        grid_size=grid_size,
        merge_size=merge_size,
        patch_embedding=_projection(patch_dim, dim),
        position_embedding=Embedding.Config(
            num_embeddings=grid_size * grid_size,
            embedding_dim=dim,
            param_init=_EMBEDDING_INIT,
        ),
        layers=[
            SigLIPBlock.Config(
                layer_norm1=_norm(),
                self_attn=SigLIPAttention.Config(
                    dim=dim,
                    n_heads=n_heads,
                    q_proj=_projection(dim, dim),
                    k_proj=_projection(dim, dim),
                    v_proj=_projection(dim, dim),
                    out_proj=_projection(dim, dim),
                    inner_attention=_inner_attention(attn_backend),
                ),
                layer_norm2=_norm(),
                mlp=SigLIPMLP.Config(
                    fc1=_projection(dim, hidden_dim),
                    fc2=_projection(hidden_dim, dim),
                    act=GELU.Config(approximate="tanh"),
                ),
            )
            for _ in range(n_layers)
        ],
        post_layernorm=_norm(),
        modality_projection=Linear.Config(
            in_features=dim * merge_size**2,
            out_features=text_dim,
            param_init=_LINEAR_INIT,
        ),
    )


def _256m(attn_backend: str) -> SmolVLM2Model.Config:
    dim = 576
    n_heads = 9
    head_dim = 64
    n_layers = 30
    vocab_size = 49280
    max_seq_len = 8192
    norm_eps = 1e-5
    return SmolVLM2Model.Config(
        dim=dim,
        vocab_size=vocab_size,
        tok_embeddings=Embedding.Config(
            num_embeddings=vocab_size, embedding_dim=dim, param_init=_EMBEDDING_INIT
        ),
        norm=RMSNorm.Config(
            normalized_shape=dim, eps=norm_eps, param_init=_NORM_INIT
        ),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=_output_linear_init(dim),
        ),
        layers=_build_text_layers(
            n_layers=n_layers,
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=3,
            head_dim=head_dim,
            hidden_dim=1536,
            max_seq_len=max_seq_len,
            rope_theta=100000,
            norm_eps=norm_eps,
            attn_backend=attn_backend,
        ),
        vision_encoder=_build_vision_encoder(
            # SigLIP-base. layer_norm_eps and the tanh GELU are the SigLIP
            # defaults; the SmolVLM2 vision config states neither.
            n_layers=12,
            dim=768,
            n_heads=12,
            hidden_dim=3072,
            image_size=IMAGE_SIZE,
            patch_size=PATCH_SIZE,
            merge_size=MERGE_SIZE,
            text_dim=dim,
            norm_eps=1e-6,
            attn_backend=attn_backend,
        ),
    )


def _debugmodel(attn_backend: str) -> SmolVLM2Model.Config:
    """Two decoder layers and two vision layers, real geometry otherwise.

    Keeps every shape that affects the vision/text fusion (patch grid, merge
    size, vision token count, vocab) so a debug run exercises the same code
    paths; only depth is cut.
    """
    config = _256m(attn_backend)
    config.layers = config.layers[:2]
    config.vision_encoder.layers = config.vision_encoder.layers[:2]
    return config


smolvlm2_configs = {
    "256M": _256m,
    "debugmodel": _debugmodel,
}


def model_registry(
    flavor: str,
    attn_backend: str = "sdpa",
    converters: list[ModelConfigConverter.Config] | None = None,
) -> ModelSpec:
    """Build a SmolVLM2 ModelSpec.

    ``attn_backend`` defaults to ``sdpa`` rather than ``flex``: the vision tower
    is bidirectional, and image captioning puts one document per sample, so the
    block-causal masking that flex/varlen exist for buys nothing here. sdpa is
    also the only backend that runs on AWS Trainium.
    """
    config = smolvlm2_configs[flavor](attn_backend=attn_backend)
    if converters is not None:
        validate_converter_order(converters)
        for c in converters:
            c.build().convert(config)
    return ModelSpec(
        name="smolvlm2",
        flavor=flavor,
        model=config,
        parallelize_fn=parallelize_smolvlm2,
        pipelining_fn=pipeline_llm,
        post_optimizer_build_fn=None,
        state_dict_adapter=SmolVLM2StateDictAdapter,
    )
