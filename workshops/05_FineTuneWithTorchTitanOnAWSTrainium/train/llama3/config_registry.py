# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""llama3 training configs retargeted for AWS Trainium (Neuron).

Each function reuses the stock torchtitan llama3 ``Trainer.Config`` and only rewrites
the attention/RoPE choice, so everything else (dims, init, parallelize fn, state-dict
adapter, dataloader) stays exactly upstream.
"""

import dataclasses as dc

from torchtitan.models.common import CosSinRoPE
from torchtitan.models.common.attention import ScaledDotProductAttention
from torchtitan.models.llama3.config_registry import (
    llama3_8b as _base_8b,
    llama3_debugmodel as _base_debugmodel,
)
from torchtitan.trainer import Trainer

from ..compile_support import register_neuron_rms_norm_decomposition
from ..metrics import NeuronMetricsProcessor

# Ensure the RMSNorm decomposition is in torch-neuronx's compile table before any
# torch.compile(backend="neuron"). Importing this config module (which ConfigManager
# does for --module train.llama3) is enough; harmless when not compiling.
register_neuron_rms_norm_decomposition()


def _neuronize(model_cfg) -> None:
    """Swap every layer's attention to sdpa and RoPE to the real-valued CosSinRoPE.

    On AWS Trainium two stock choices do not run:

    * **FlexAttention** builds its block mask under ``torch.compile``, which routes to
      inductor -- and inductor has no scheduling backend registered for the ``neuron``
      device (it fails in ``get_backend_features`` with ``assert scheduling_ctor``).
      ``ScaledDotProductAttention`` keeps a static ``[batch, seq_len]`` shape and
      torch-neuronx routes it to a fused NKI flash-attention kernel.
    * **ComplexRoPE** uses complex dtypes that neuronx-cc rejects (NCC_EVRF004).
      ``CosSinRoPE`` is the real-valued equivalent and has *identical* config fields,
      so the values copy across exactly.

    Correctness note: sdpa honours only a boolean ``is_causal`` and cannot consume the
    per-document positions the packing dataloader emits, so it attends across packed
    document boundaries. This is the pre-2026-06 upstream sdpa behaviour and is the
    accepted trade for running on Neuron at all (upstream deprecated sdpa for LMs for
    exactly this reason).
    """
    for layer in model_cfg.layers:
        att = layer.attention
        att.inner_attention = ScaledDotProductAttention.Config()
        rope = att.rope
        fields = {f.name: getattr(rope, f.name) for f in dc.fields(rope)}
        # CosSinRoPE implements "none"/"yarn" but not llama long-context scaling;
        # disable it (irrelevant for base training, which stays within the original
        # context length).
        if fields.get("scaling") == "llama":
            fields["scaling"] = "none"
        att.rope = CosSinRoPE.Config(**fields)


def _neuron_metrics(m):
    """Upgrade the stock metrics config to the Trackio-capable one, preserving fields.

    The base llama3 config sets ``metrics=MetricsProcessor.Config(...)``; swap it for
    ``NeuronMetricsProcessor.Config`` so ``--metrics.enable-trackio`` is available.
    """
    return NeuronMetricsProcessor.Config(
        **{f.name: getattr(m, f.name) for f in dc.fields(m)}
    )


def llama3_debugmodel() -> Trainer.Config:
    """llama3 debug model on Neuron. Eager by default; enable compile via CLI."""
    cfg = _base_debugmodel()
    _neuronize(cfg.model_spec.model)
    cfg.metrics = _neuron_metrics(cfg.metrics)
    return cfg


def llama3_8b() -> Trainer.Config:
    """llama3 8B on Neuron."""
    cfg = _base_8b()
    _neuronize(cfg.model_spec.model)
    cfg.metrics = _neuron_metrics(cfg.metrics)
    return cfg
