# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HuggingFace <-> torchtitan state dict conversion for SmolVLM2.

Almost the whole mapping is a name rename. Two things are not:

* **Q/K are not permuted.** The llama3 adapter reverse-permutes q_proj/k_proj
  because ``ComplexRoPE`` interleaves the two halves of each head. SmolVLM2 sets
  ``rope_interleaved: false`` and we build it with :class:`CosSinRoPE`, whose
  ``rotate_half`` layout is exactly HuggingFace's, so the weights transfer
  as-is.
* **The vision patch embedding changes rank.** HuggingFace stores a
  ``Conv2d`` kernel ``[768, 3, 16, 16]``; we consume pre-patchified inputs with a
  ``Linear``, so it is flattened to ``[768, 768]``. The flatten order (c, kh, kw)
  matches the ``(c pt ph pw)`` feature order that ``vision_to_patches`` emits.
"""

import re
from typing import Any

from torchtitan.models.common.rope import CosSinRoPE
from torchtitan.protocols.state_dict_adapter import StateDictAdapter

# State-dict suffixes of the LoRA adapter parameters (torchtitan's ``lora_a`` /
# ``lora_b`` submodules).
LORA_ADAPTER_SUFFIXES = (".lora_a.weight", ".lora_b.weight")
from torchtitan.tools.logging import logger

from .model import SmolVLM2Model

# Keys with a layer index, keyed by the HF name with the index replaced by "{}".
_LAYERED_FROM_HF_MAP = {
    # Text decoder
    "model.text_model.layers.{}.self_attn.q_proj.weight": "layers.{}.attention.qkv_linear.wq.weight",
    "model.text_model.layers.{}.self_attn.k_proj.weight": "layers.{}.attention.qkv_linear.wk.weight",
    "model.text_model.layers.{}.self_attn.v_proj.weight": "layers.{}.attention.qkv_linear.wv.weight",
    "model.text_model.layers.{}.self_attn.o_proj.weight": "layers.{}.attention.wo.weight",
    "model.text_model.layers.{}.mlp.gate_proj.weight": "layers.{}.feed_forward.w1.weight",
    "model.text_model.layers.{}.mlp.up_proj.weight": "layers.{}.feed_forward.w3.weight",
    "model.text_model.layers.{}.mlp.down_proj.weight": "layers.{}.feed_forward.w2.weight",
    "model.text_model.layers.{}.input_layernorm.weight": "layers.{}.attention_norm.weight",
    "model.text_model.layers.{}.post_attention_layernorm.weight": "layers.{}.ffn_norm.weight",
    "model.text_model.layers.{}.self_attn.rotary_emb.inv_freq": None,
    # Vision tower. Names below the layer index already match, so these entries
    # exist only to move the prefix.
    **{
        f"model.vision_model.encoder.layers.{{}}.{suffix}": (
            f"vision_encoder.layers.{{}}.{suffix}"
        )
        for name in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.out_proj",
            "mlp.fc1",
            "mlp.fc2",
            "layer_norm1",
            "layer_norm2",
        )
        for suffix in (f"{name}.weight", f"{name}.bias")
    },
}

# Keys without a layer index.
_FLAT_FROM_HF_MAP = {
    "model.text_model.embed_tokens.weight": "tok_embeddings.weight",
    "model.text_model.norm.weight": "norm.weight",
    "lm_head.weight": "lm_head.weight",
    "model.vision_model.embeddings.patch_embedding.weight": "vision_encoder.patch_embedding.weight",
    "model.vision_model.embeddings.patch_embedding.bias": "vision_encoder.patch_embedding.bias",
    "model.vision_model.embeddings.position_embedding.weight": "vision_encoder.position_embedding.weight",
    "model.vision_model.post_layernorm.weight": "vision_encoder.post_layernorm.weight",
    "model.vision_model.post_layernorm.bias": "vision_encoder.post_layernorm.bias",
    "model.connector.modality_projection.proj.weight": "vision_encoder.modality_projection.weight",
}

_HF_PATCH_EMBEDDING = "model.vision_model.embeddings.patch_embedding.weight"
_TT_PATCH_EMBEDDING = "vision_encoder.patch_embedding.weight"

# Matches both prefixes a layer index can carry ("layers.0." for the decoder,
# "vision_encoder.layers.0." / "...encoder.layers.0." for the tower). Substring
# tests like ".layers." miss the decoder keys, which have no leading dot.
_LAYER_INDEX = re.compile(r"layers\.(\d+)\.")


class SmolVLM2StateDictAdapter(StateDictAdapter):
    def __init__(
        self,
        model_config: SmolVLM2Model.Config,
        hf_assets_path: str | None,
    ):
        super().__init__(model_config, hf_assets_path)
        self.from_hf_map = {**_LAYERED_FROM_HF_MAP, **_FLAT_FROM_HF_MAP}
        self.to_hf_map = {v: k for k, v in self.from_hf_map.items() if v is not None}

    def from_hf(self, hf_state_dict: dict[str, Any]) -> dict[str, Any]:
        self._validate_hf_rope_config(CosSinRoPE.Config)

        state_dict = {}
        for key, value in hf_state_dict.items():
            if match := _LAYER_INDEX.search(key):
                layer_num = match.group(1)
                abstract_key = _LAYER_INDEX.sub("layers.{}.", key, count=1)
                new_key = self.from_hf_map[abstract_key]
                if new_key is None:
                    continue
                new_key = new_key.format(layer_num)
            else:
                new_key = self.from_hf_map[key]
                if key == _HF_PATCH_EMBEDDING:
                    value = value.flatten(1)
            state_dict[new_key] = value

        return state_dict

    def to_hf(self, state_dict: dict[str, Any]) -> dict[str, Any]:
        # pyrefly: ignore [missing-attribute]
        vision = self.model_config.vision_encoder
        patch_size = int((vision.patch_embedding.in_features // 3) ** 0.5)

        hf_state_dict = {}
        num_lora_skipped = 0
        for key, value in state_dict.items():
            # LoRA adapters have no HF counterpart -- `lora_a`/`lora_b` are
            # torchtitan-only submodules of an adapted Linear -- so they are
            # dropped rather than mapped. Dropping is what the *load* path needs:
            # `dcp_load` calls this to build the set of tensors to read out of the
            # HF checkpoint (``components/checkpointer/dcp.py:362``), and since the
            # adapters are not in that file they must be left at their kaiming/zeros
            # init. Mapping them instead is a KeyError, which is what made
            # SMOLVLM2_LORA=1 unable to start at all. Merging them here would be
            # wrong: on the load path the values are load *targets* whose contraction
            # dim is FSDP-sharded, so a merge would mean hidden collectives inside a
            # checkpoint read.
            if key.endswith(LORA_ADAPTER_SUFFIXES):
                num_lora_skipped += 1
                continue
            if match := _LAYER_INDEX.search(key):
                layer_num = match.group(1)
                abstract_key = _LAYER_INDEX.sub("layers.{}.", key, count=1)
                new_key = self.to_hf_map[abstract_key].format(layer_num)
            else:
                new_key = self.to_hf_map[key]
                if key == _TT_PATCH_EMBEDDING:
                    # Restore the Conv2d kernel shape [out, 3, patch, patch].
                    value = value.view(-1, 3, patch_size, patch_size)
            hf_state_dict[new_key] = value

        if num_lora_skipped:
            logger.warning(
                f"Dropped {num_lora_skipped} LoRA adapter tensors, which have no "
                "HuggingFace equivalent. Correct when loading, but an HF checkpoint "
                "*written* from here holds the frozen base weights only -- the "
                "fine-tune is not in it. To keep a LoRA fine-tune, save without "
                "--checkpoint.last_save_in_hf: the model-only DCP checkpoint in "
                "checkpoint/step-<N> holds the adapters."
            )

        return hf_state_dict
