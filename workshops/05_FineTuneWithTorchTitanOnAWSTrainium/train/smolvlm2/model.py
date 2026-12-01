# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""SmolVLM2 vision-language model.

A llama3-style text decoder (30 layers, GQA 9/3, dim 576) with a SigLIP vision
tower whose output is projected into the decoder's hidden size and substituted
for the ``<image>`` placeholder tokens in the text sequence.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn

from torchtitan.models.common.attention import AttentionMasksType
from torchtitan.models.common.decoder import Decoder
from .vision_encoder import SigLIPVisionEncoder
from torchtitan.models.utils import get_dense_model_nparams_and_flops


class SmolVLM2Model(Decoder):
    """SmolVLM2: SigLIP tower + pixel-shuffle connector + llama3-style decoder."""

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        vision_encoder: SigLIPVisionEncoder.Config

        def get_nparams_and_flops(
            self, model: nn.Module, seq_len: int
        ) -> tuple[int, int]:
            """Parameter count for the whole model, FLOPs for the decoder only.

            The FLOPs figure is per *text* token, so the vision tower cannot be
            folded into it: the tower runs once per image over a fixed 1024
            patches, and how many images a batch carries is a property of the
            data, not of this config. Its parameters are therefore subtracted
            back out, which makes the reported MFU a lower bound.
            """
            attn = self.first_attention
            # pyrefly: ignore [missing-attribute]
            n_heads = attn.n_heads
            # pyrefly: ignore [missing-attribute]
            head_dim = attn.head_dim or self.dim // n_heads

            nparams, num_flops_per_token = get_dense_model_nparams_and_flops(
                model,
                n_layers=len(self.layers),
                n_heads=n_heads,
                head_dims=2 * head_dim,
                seq_len=seq_len,
                enable_weight_tying=self.enable_weight_tying,
            )
            vision_nparams = sum(
                # pyrefly: ignore [missing-attribute]
                p.numel()
                for p in model.vision_encoder.parameters()
            )
            return nparams, num_flops_per_token - 6 * vision_nparams

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.vision_encoder = config.vision_encoder.build()

    def _scatter_vision_embeds(
        self,
        inputs_embeds: torch.Tensor,
        *,
        vision_embeds: torch.Tensor,
        image_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Replace embeddings at placeholder positions with vision embeddings.

        Deliberately index-free: everything below is a fixed-shape op, so the
        graph does not depend on *where* the placeholders are or how many there
        are. That is required on AWS Trainium, where a host sync (``.item()``)
        to read placeholder offsets would both stall the pipeline and recompile
        per batch.

        The i-th ``True`` in ``image_mask`` consumes the i-th row of
        ``vision_embeds``, matching the order the collator concatenated images
        in. If the mask selects more positions than there are vision rows the
        surplus positions all read the last row; the dataloader is responsible
        for emitting exactly ``n_vision_tokens`` placeholders per image, and the
        clamp only keeps the gather in bounds rather than papering over that.

        Args:
            inputs_embeds: Text embeddings ``(batch, seq_len, dim)``.
            vision_embeds: ``(num_images, n_vision_tokens, dim)``.
            image_mask: ``(batch, seq_len)`` bool, True at placeholders.

        Returns:
            ``(batch, seq_len, dim)``
        """
        bs, seq_len, dim = inputs_embeds.shape
        flat_mask = image_mask.reshape(-1)
        vision_flat = vision_embeds.reshape(-1, dim)

        # Rank of each position among the placeholders that precede it. int32
        # keeps the cumsum and the gather index narrow.
        slot = flat_mask.to(torch.int32).cumsum(0) - 1
        slot = slot.clamp(min=0, max=vision_flat.shape[0] - 1)

        gathered = vision_flat.index_select(0, slot)
        return torch.where(
            flat_mask.unsqueeze(-1), gathered, inputs_embeds.reshape(-1, dim)
        ).view(bs, seq_len, dim)

    def forward(  # pyrefly: ignore [bad-override]
        self,
        tokens: torch.Tensor,
        *,
        pixel_values: torch.Tensor | None = None,
        grid_thw: torch.Tensor | None = None,
        attention_masks: AttentionMasksType | None = None,
        positions: torch.Tensor | None = None,
        special_tokens: dict[str, int] | None = None,
        **ignored,
    ):
        """Args mirror the multimodal collator's batch dict.

        ``grid_thw`` is accepted and ignored: SmolVLM2 fixes images at 512px, so
        the grid is always ``(1, 32, 32)`` and the vision encoder needs no
        per-image shape information. Video kwargs land in ``ignored`` -- the
        video path is not wired up (see the module docstring).
        """
        x = self.tok_embeddings(tokens) if self.tok_embeddings is not None else tokens

        if pixel_values is not None:
            if special_tokens is None:
                raise ValueError(
                    "special_tokens is required when pixel_values is passed; "
                    "the image placeholder id comes from the tokenizer."
                )
            vision_embeds = self.vision_encoder(
                pixel_values.to(x.dtype)
            )
            x = self._scatter_vision_embeds(
                x,
                vision_embeds=vision_embeds,
                image_mask=tokens == special_tokens["image_id"],
            )

        for layer in self.layers.values():
            x = layer(x, attention_masks, positions)

        x = self.norm(x) if self.norm is not None else x
        if self._skip_lm_head:
            return x
        return self.lm_head(x) if self.lm_head is not None else x
