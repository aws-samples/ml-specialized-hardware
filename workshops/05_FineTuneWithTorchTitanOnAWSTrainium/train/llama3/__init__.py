# Copyright (c) 2026 Amazon.com and Affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Neuron-retargeted llama3 configs for public torchtitan.

Reuses torchtitan's llama3 model, parallelize function and state-dict adapter as-is;
only the per-layer attention and RoPE configs are swapped for Neuron-viable ones. The
config functions live in ``config_registry`` so that
``--module train.llama3 --config <name>`` resolves them.
"""
