# Copyright (c) 2026 Amazon.com and Affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Out-of-tree code to run **public** torchtitan (torchtitan_main, v0.3.0) on AWS
Trainium (Neuron), without editing the torchtitan checkout.

Load a Neuron-retargeted model through torchtitan's own ``--module`` mechanism, e.g.
``--module train.llama3 --config llama3_debugmodel``. See ``run_neuron.sh``.

What this package supplies, and why (each maps to a gap found probing stock 0.3.0 on
Neuron -- see the workshop notes):

* Model configs that use ``sdpa`` attention + real-valued ``CosSinRoPE`` instead of
  FlexAttention + ``ComplexRoPE``. Flex compiles its block mask through inductor, which
  has no scheduling backend for the ``neuron`` device; complex RoPE uses dtypes
  neuronx-cc rejects. (``train/llama3``)
* A one-time registration of the ``aten._fused_rms_norm`` decomposition into
  torch-neuronx's compile table, needed only when compiling the model on Neuron.
  (``train/compile_support.py`` -- imported explicitly, not on package import.)
* A ``CheckpointManager`` subclass that routes DCP's object-collective coordination
  through a gloo group. (``train/checkpoint.py``)

Nothing here monkeypatches torchtitan; it plugs in through torchtitan's documented
extension points (``--module`` model registration and ``Config`` subclassing).
"""
