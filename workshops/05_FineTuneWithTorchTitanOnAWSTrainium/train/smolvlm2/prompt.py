# Copyright (c) 2026 Amazon.com and Affiliates.
# SPDX-License-Identifier: Apache-2.0

"""SmolVLM2's prompt format, reproduced for training.

The checkpoint was instruction-tuned through ``SmolVLMProcessor`` plus the chat
template shipped in ``chat_template.json``, so its vision tokens only mean what
they meant during pretraining if they arrive wrapped the same way: each tile
introduced by ``<fake_token_around_image>`` and a ``<row_i_col_j>`` marker, the
whole-image thumbnail introduced by ``<global-img>``, and the lot embedded in a
``User:``/``Assistant:`` turn ending in ``<end_of_utterance>``. Feeding bare
``<image>`` runs instead moves the model off the distribution it was tuned on,
which shows up as a loss that barely responds to the image.

This is the training-time counterpart, so it also decides what is *supervised*:
the returned prompt is masked out of the labels and only the completion is
trained on.
"""

from torchtitan.components.tokenizer import MultiModalTokenizer

__all__ = ["CAPTION_INSTRUCTION", "format_smolvlm2_prompt"]

# Constant across samples, so it costs the model nothing to learn and gives the
# fine-tune the same "user asks, assistant answers" shape as the instruct data.
CAPTION_INSTRUCTION = "Describe the image briefly."

_GLOBAL_IMAGE_TOKEN = "<global-img>"


def _image_block(
    *,
    tokens_per_tile: int,
    tile_grid: int,
    fake_token: str,
    image_token: str,
) -> str:
    """Render one image's placeholders, mirroring HF's ``_prompt_split_image``.

    ``tile_grid == 1`` collapses to ``_prompt_single_image``: no row/column
    markers, but still the ``<global-img>`` marker, since HF emits it for the
    unsplit case too.
    """
    tile = image_token * tokens_per_tile
    thumbnail = f"{fake_token}{_GLOBAL_IMAGE_TOKEN}{tile}{fake_token}"

    if tile_grid == 1:
        return thumbnail

    parts = []
    for row in range(tile_grid):
        for col in range(tile_grid):
            parts.append(f"{fake_token}<row_{row + 1}_col_{col + 1}>{tile}")
        parts.append("\n")
    # The blank line before the thumbnail is HF's, not a typo: the row loop's
    # last "\n" closes the grid and this one separates it from the global view.
    parts.append(f"\n{thumbnail}")
    return "".join(parts)


def format_smolvlm2_prompt(
    texts: list[str | None],
    *,
    num_vision_tokens: list[int],
    tile_grid: int,
    tokenizer: MultiModalTokenizer,
    instruction: str = CAPTION_INSTRUCTION,
) -> tuple[str, str]:
    """Build a masked ``(prompt, completion)`` pair in SmolVLM2's chat format.

    The last non-``None`` entry of ``texts`` is the target -- for a captioning
    dataset that is the caption -- and becomes the completion. Everything before
    it (images and any leading text) becomes the user turn; if that leaves the
    user turn without text, ``instruction`` stands in for the question the
    captioning dataset does not have.

    Args:
        texts: Interleaved text with ``None`` at each image position, as passed
            to the sample processors.
        num_vision_tokens: Vision tokens *per tile*, one entry per image. Every
            tile of an image has the same size, so one count covers them all.
        tile_grid: Tiles per dimension, matching the dataloader's
            ``image_split_grid``. Each image contributes ``tile_grid ** 2 + 1``
            tiles, hence ``(tile_grid ** 2 + 1) * num_vision_tokens[i]``
            placeholders -- **except at ``tile_grid == 1``**, which is one tile and
            ``num_vision_tokens[i]`` placeholders, not two. That matches
            ``process_image_tiles``, which short-circuits to a single un-split
            image with no thumbnail rather than following the formula.
        tokenizer: Supplies the image and ``<fake_token_around_image>`` strings,
            so the markers cannot drift from the ids the collator hands the model.
        instruction: User text for image-only samples.

    Returns:
        ``(prompt, completion)``. The caller masks the prompt out of the labels,
        so the prompt carries the BOS (``<|im_start|>``) and the completion the
        EOS (``<end_of_utterance>``); neither adds them itself.

    Raises:
        ValueError: If ``texts`` has a different number of image slots than
            ``num_vision_tokens`` has entries.
    """
    num_images = sum(text is None for text in texts)
    if num_images != len(num_vision_tokens):
        raise ValueError(
            f"{num_images} image slots in texts but {len(num_vision_tokens)} "
            "vision token counts; the sample processor and the formatter "
            "disagree on how many images this sample has."
        )

    # The completion is the last text; everything before it is context.
    completion_idx = max(
        (i for i, text in enumerate(texts) if text is not None), default=None
    )
    completion = "" if completion_idx is None else texts[completion_idx]

    parts = []
    image_idx = 0
    has_user_text = False
    for i, text in enumerate(texts):
        if i == completion_idx:
            continue
        if text is None:
            parts.append(
                _image_block(
                    tokens_per_tile=num_vision_tokens[image_idx],
                    tile_grid=tile_grid,
                    # pyrefly: ignore [missing-attribute]
                    fake_token=tokenizer.vision_start_token,
                    # pyrefly: ignore [missing-attribute]
                    image_token=tokenizer.image_token,
                )
            )
            image_idx += 1
        else:
            parts.append(text)
            has_user_text = True

    if num_images > 0 and not has_user_text:
        parts.append(instruction)

    # ``User:`` with no space is what the chat template emits when the turn opens
    # with an image; the assistant turn always gets the space.
    separator = ":" if texts and texts[0] is None else ": "
    # pyrefly: ignore [bad-argument-type]
    end_of_turn: str = tokenizer.eos_token
    prompt = f"User{separator}{''.join(parts)}{end_of_turn}\nAssistant:"
    return prompt, f" {completion}"
