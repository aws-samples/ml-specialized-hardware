# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""Fallback HF config for model_type=ergo (transformers has none).

Only registered when nothing else (e.g. vllm_neuron.model.ergo.config) did.
"""
from typing import Any

from transformers.configuration_utils import PretrainedConfig


class ErgoConfig(PretrainedConfig):
    model_type = "ergo"

    def __init__(self, vocab_size: int = 262144, hidden_size: int = 8192,
                 intermediate_size: int = 4096, num_hidden_layers: int = 64,
                 num_attention_heads: int = 64, num_key_value_heads: int = 8,
                 head_dim: int = 128, max_position_embeddings: int = 1048576,
                 rope_theta: float = 1_000_000.0, rms_norm_eps: float = 1e-12,
                 tie_word_embeddings: bool = False, **kwargs: Any) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        # Remaining Ergo fields (num_experts, moe_*, global_attention_*, ...)
        # are kept as plain attributes by PretrainedConfig(**kwargs).
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
