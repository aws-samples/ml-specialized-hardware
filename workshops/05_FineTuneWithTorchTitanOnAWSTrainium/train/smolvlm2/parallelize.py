# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Parallelization for SmolVLM2.

Applies activation checkpointing, compile and FSDP2 to both the text decoder and
the vision tower. Tensor and context parallelism are rejected -- see
``parallelize_smolvlm2``.
"""

import torch.nn as nn

from torchtitan.config import (
    CompileConfig,
    ParallelismConfig,
    TORCH_DTYPE_MAP,
    TrainingConfig,
)
from torchtitan.distributed import ParallelDims
from torchtitan.distributed.activation_checkpoint import ActivationCheckpointingConfig
from torchtitan.distributed.compile import apply_compile
from torchtitan.distributed.fsdp import (
    apply_fsdp_to_decoder,
    apply_fsdp_to_vision_encoder,
)
from torchtitan.distributed.full_dtensor import resolve_fsdp_mesh


def parallelize_smolvlm2(
    model: nn.Module,
    *,
    parallel_dims: ParallelDims,
    training: TrainingConfig,
    parallelism: ParallelismConfig,
    compile_config: CompileConfig,
    ac_config: ActivationCheckpointingConfig,
    dump_folder: str,
):
    """Apply activation checkpointing, compile and FSDP2 to SmolVLM2.

    SmolVLM2-256M is small enough that FSDP2 alone scales it; TP and CP are not
    supported:

    * TP would have to divide the decoder's 9 attention heads, leaving only
      degree 3 or 9, and 576-wide projections shard into slivers well below the
      size where TP's collectives pay for themselves.
    * CP would shard the sequence before the vision embeddings are scattered
      into it, so a rank could hold placeholder positions whose image lives on
      another rank.

    NOTE: The passed-in model preferably should be on meta device. Otherwise,
    the model must fit on accelerator or CPU memory.
    """
    if parallelism.spmd_backend == "full_dtensor":
        raise NotImplementedError("full_dtensor is not supported for SmolVLM2.")
    if parallel_dims.tp_enabled:
        raise NotImplementedError(
            "Tensor Parallel is not supported for SmolVLM2: the decoder has 9 "
            "attention heads and dim 576, which TP cannot usefully split."
        )
    if parallel_dims.cp_enabled:
        raise NotImplementedError(
            "Context Parallel is not supported for SmolVLM2: vision embeddings "
            "are scattered into the full sequence before the decoder runs."
        )

    model_compile_enabled = (
        compile_config.enable and "model" in compile_config.components
    )

    if ac_config is not None:
        # 0.3.0 builds an ActivationCheckpointing from the config and applies it
        # (replacing the old apply_ac helper). Apply to the decoder and the tower.
        ac = ac_config.build(dump_folder=dump_folder)
        ac.apply(model)
        ac.apply(model.vision_encoder)

    if model_compile_enabled:
        apply_compile(model, compile_config=compile_config, parallel_dims=parallel_dims)
        # apply_compile compiles the decoder's TransformerBlocks; the vision tower
        # is a separate module tree, so compile it on its own.
        apply_compile(
            model.vision_encoder,
            compile_config=compile_config,
            parallel_dims=parallel_dims,
        )

    # 0.3.0 resolves the FSDP mesh through resolve_fsdp_mesh under the default
    # spmd_types / full_dtensor backends (the old ["fsdp"] mesh-dim name no longer
    # exists there); the legacy get_mesh(["fsdp"]) path remains for partial_dtensor.
    if parallelism.spmd_backend in ("full_dtensor", "spmd_types"):
        dp_mesh, dp_mesh_dims = resolve_fsdp_mesh(parallel_dims)
    else:
        dp_mesh_names = (
            ["dp_replicate", "fsdp"]
            if parallel_dims.dp_replicate_enabled
            else ["fsdp"]
        )
        dp_mesh = parallel_dims.get_mesh(dp_mesh_names)
        dp_mesh_dims = None

    apply_fsdp_to_vision_encoder(
        model.vision_encoder,
        dp_mesh,
        param_dtype=TORCH_DTYPE_MAP[training.mixed_precision_param],
        reduce_dtype=TORCH_DTYPE_MAP[training.mixed_precision_reduce],
        reshard_after_forward_policy=parallelism.fsdp_reshard_after_forward,
        pp_enabled=parallel_dims.pp_enabled,
        dp_mesh_dims=dp_mesh_dims,
    )

    apply_fsdp_to_decoder(
        model,
        dp_mesh,
        param_dtype=TORCH_DTYPE_MAP[training.mixed_precision_param],
        reduce_dtype=TORCH_DTYPE_MAP[training.mixed_precision_reduce],
        pp_enabled=parallel_dims.pp_enabled,
        cpu_offload=training.enable_cpu_offload,
        reshard_after_forward_policy=parallelism.fsdp_reshard_after_forward,
        dp_mesh_dims=dp_mesh_dims,
        enable_symm_mem=parallelism.enable_fsdp_symm_mem,
    )

    return model
