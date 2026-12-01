# Copyright (c) 2026 Amazon.com and Affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Make ``torch.compile(backend="neuron")`` accept RMSNorm.

Under the Neuron backend, ``aten._fused_rms_norm`` (the two-result fused op that
``F.rms_norm`` lowers to) reaches TorchToNeuron as a generic ``torch.operator`` and is
"explicitly marked illegal" -- torch-mlir has no op/shape function for it, so every
RMSNorm fails ``fullgraph``. Eager escapes via a ``register_aten`` lowering, but that is
unavailable under compile. Verified on torch-neuronx 2.13 and 2.14: without this, a
compiled llama3/smolvlm2 dies at ``RMSNorm ... failed to legalize 'torch.operator'``.

The fix is to add a decomposition for the op to **torch-neuronx's own** compile
decomposition table -- the mechanism the library uses on itself for the cases its custom
call cannot legalize. This registers into ``torch_neuronx`` (the compiler), not into
torchtitan; it does not monkeypatch or wrap any torchtitan code. Call
:func:`register_neuron_rms_norm_decomposition` once before the first compile (importing a
``workshop`` model config does this).

Note ``torch._decomp.decomposition_table`` is the wrong table: the Neuron backend builds
its own via ``get_compile_decomposition_table()``.
"""

from torchtitan.tools.logging import logger

_registered = False


def register_neuron_rms_norm_decomposition() -> None:
    """Idempotently register the ``aten._fused_rms_norm`` decomposition on Neuron."""
    global _registered
    if _registered:
        return

    import torch
    from torch._decomp import get_decompositions

    try:
        from torch_neuronx.neuron_dynamo_backend import decompositions
    except ImportError:
        # Not a Neuron environment (torch-neuronx absent). Nothing to do; a non-neuron
        # compile backend does not need this.
        _registered = True
        return

    op = torch.ops.aten._fused_rms_norm.default
    # Direct assignment (not the guarded register): on 2.14 the table already has an
    # entry that the compile path still cannot legalize, so overwrite it with the
    # torch-native decomposition, which lowers cleanly. Proven fwd+bwd.
    decompositions.neuron_decompositions[op] = get_decompositions(
        [torch.ops.aten._fused_rms_norm]
    )[op]
    _registered = True
    logger.info(
        "workshop: registered aten._fused_rms_norm decomposition for the Neuron "
        "compile backend."
    )
