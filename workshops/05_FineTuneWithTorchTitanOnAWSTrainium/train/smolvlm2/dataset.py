# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Self-contained VQA dataset for SmolVLM2 on public torchtitan 0.3.0.

Public 0.3.0 ships a Qwen-VL-shaped multimodal pipeline (native-resolution,
pixel-budget patches). SmolVLM2 needs the opposite: a SigLIP tower with a fixed
512x512 input and the Idefics3/LLaVA-NeXT "any-resolution" tiling, plus a
prompt-formatter path that supervises only the answer. That pipeline lived in the
0.2.2 fork as in-tree edits to ``mm_datasets.py``; this module reimplements it
out-of-tree, reusing the leaf helpers whose signatures are unchanged in 0.3.0
(``MultiModalCollator``, ``MMSamplePacker``, ``calculate_vision_tokens``,
``smart_resize``, ``ParallelAwareDataloader``, ``MultiModalTokenizer``) and porting
the fork-only pieces (fixed-size ``process_image``, image tiling, the SigLIP sample
processor, the local-VQA loader, and the prompt-formatter dataset/loader).
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import einops as E
import requests
import torch
import torchvision.io
import torchvision.transforms.v2.functional as TVF
from datasets import Dataset, Image as HFImage, load_dataset
from datasets.distributed import split_dataset_by_node
from PIL import Image
from torch.distributed.checkpoint.stateful import Stateful
from torch.utils.data import IterableDataset

from torchtitan.components.dataloader import ParallelAwareDataloader
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.components.tokenizer import MultiModalTokenizer
from torchtitan.hf_datasets import DatasetConfig
from torchtitan.hf_datasets.multimodal.mm_collator import MultiModalCollator
from torchtitan.hf_datasets.multimodal.utils.image import (
    calculate_vision_tokens,
    smart_resize,
)
from torchtitan.hf_datasets.multimodal.utils.packing import MMSamplePacker
from torchtitan.tools.logging import logger

PromptFormatter = Callable[..., tuple[str, str]]
"""``formatter(texts, num_vision_tokens=..., tile_grid=..., tokenizer=...)`` ->
``(prompt, completion)``. The prompt is masked out of the labels; only the
completion is trained on. See ``train.smolvlm2.prompt``."""


# ---------------------------------------------------------------------------
# Image preprocessing (fixed-size SigLIP path + any-resolution tiling).
# Ported from the fork's utils/image.py; 0.3.0's process_image is the Qwen
# pixel-budget variant and has no fixed_image_size, so it cannot be reused.
# ---------------------------------------------------------------------------
def _decode_image(image: str | bytes | Image.Image) -> torch.Tensor:
    """Decode an image to a (C, H, W) uint8 RGB tensor."""
    if isinstance(image, str) and image.startswith("http"):
        image = requests.get(image, timeout=10).content
    if isinstance(image, bytes):
        raw = torch.frombuffer(bytearray(image), dtype=torch.uint8)
        return torchvision.io.decode_image(raw, mode=torchvision.io.ImageReadMode.RGB)
    elif isinstance(image, str):
        return torchvision.io.decode_image(image, mode=torchvision.io.ImageReadMode.RGB)
    else:
        if image.mode != "RGB":
            image = image.convert("RGB")
        return TVF.pil_to_tensor(image)


def process_image(
    image: str | bytes | Image.Image,
    patch_size: int = 16,
    merge_size: int = 2,
    max_pixels: int = 16777216,
    min_pixels: int = 65536,
    image_mean: tuple[float, ...] = (0.5, 0.5, 0.5),
    image_std: tuple[float, ...] = (0.5, 0.5, 0.5),
    fixed_image_size: int | None = None,
) -> torch.Tensor | None:
    """Decode, resize and normalize one image to (1, H, W, C) float32.

    With ``fixed_image_size`` set (SigLIP/CLIP towers with a learned fixed-length
    position embedding, and the only way to keep a static vision shape on Trainium)
    every image becomes exactly ``fixed_image_size`` on both sides. Otherwise it
    resizes to a pixel budget with both sides a multiple of ``patch_size*merge_size``.
    """
    try:
        img_tensor = _decode_image(image)
        _, original_height, original_width = img_tensor.shape
        factor = patch_size * merge_size

        if fixed_image_size is not None:
            if fixed_image_size % factor != 0:
                raise ValueError(
                    f"fixed_image_size ({fixed_image_size}) must be a multiple of "
                    f"patch_size * merge_size ({factor})."
                )
            resized_height = resized_width = fixed_image_size
        else:
            if original_height < factor or original_width < factor:
                scale = max(factor / original_width, factor / original_height)
                original_width = int(original_width * scale)
                original_height = int(original_height * scale)
            resized_height, resized_width = smart_resize(
                original_height,
                original_width,
                factor=factor,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
            )

        img_tensor = TVF.resize(
            img_tensor,
            [resized_height, resized_width],
            interpolation=TVF.InterpolationMode.BICUBIC,
            antialias=True,
        )
        img_tensor = TVF.to_dtype(img_tensor, torch.float32, scale=True)
        img_tensor = TVF.normalize(
            img_tensor, list(image_mean), list(image_std), inplace=True
        )
        return img_tensor.permute(1, 2, 0).unsqueeze(0)  # (C,H,W) -> (1,H,W,C)
    except Exception as e:
        logger.warning(f"Error processing image: {e}")
        return None


def split_image_into_tiles(image: torch.Tensor, *, grid: int) -> list[torch.Tensor]:
    """Split a ``(T,H,W,C)`` image into ``grid*grid`` row-major tiles."""
    _, height, width, _ = image.shape
    if height % grid != 0 or width % grid != 0:
        raise ValueError(
            f"Image {height}x{width} is not divisible into a {grid}x{grid} grid."
        )
    tiles = E.rearrange(
        image, "t (gh th) (gw tw) c -> (gh gw) t th tw c", gh=grid, gw=grid
    )
    return [tile.contiguous() for tile in tiles]


def process_image_tiles(
    image: str | bytes | Image.Image,
    *,
    split_grid: int,
    fixed_image_size: int,
    patch_size: int,
    merge_size: int,
    image_mean: tuple[float, ...],
    image_std: tuple[float, ...],
) -> list[torch.Tensor] | None:
    """Preprocess one image into ``split_grid**2 + 1`` fixed-size tiles.

    The Idefics3/SmolVLM "any-resolution" scheme: ``split_grid**2`` crops of a
    larger copy plus one global thumbnail (last), or a single tile when
    ``split_grid == 1``. Fixed tile count keeps the vision shape identical across
    samples, which Trainium's one-graph-per-shape compile requires.
    """
    common = {
        "patch_size": patch_size,
        "merge_size": merge_size,
        "image_mean": image_mean,
        "image_std": image_std,
        "min_pixels": fixed_image_size**2,
        "max_pixels": fixed_image_size**2,
    }
    if split_grid == 1:
        single = process_image(image, fixed_image_size=fixed_image_size, **common)
        return None if single is None else [single]

    large = process_image(
        image, fixed_image_size=fixed_image_size * split_grid, **common
    )
    thumbnail = process_image(image, fixed_image_size=fixed_image_size, **common)
    if large is None or thumbnail is None:
        return None
    return split_image_into_tiles(large, grid=split_grid) + [thumbnail]


# ---------------------------------------------------------------------------
# Sample processing.
# ---------------------------------------------------------------------------
def _process_mm_sample(
    texts: list[str | None],
    images: list[bytes | None],
    tokenizer: MultiModalTokenizer,
    patch_size: int,
    spatial_merge_size: int,
    image_mean: tuple[float, ...],
    image_std: tuple[float, ...],
    fixed_image_size: int,
    image_split_grid: int,
    prompt_formatter: PromptFormatter,
    **kwargs,
) -> dict[str, Any] | None:
    """SigLIP fixed-tile processing with prompt-formatter supervision.

    Only the prompt-formatter path is kept (SmolVLM2 always supplies one): the
    prompt is masked to IGNORE_INDEX, the completion (answer) is trained with EOS,
    and vision placeholder ids are masked too.
    """
    if not texts or len(texts) != len(images):
        return None

    processed_images: list[torch.Tensor] = []
    num_image_tokens: list[int] = []
    for idx, img in enumerate(images):
        if img is None:
            continue
        tiles = process_image_tiles(
            img,
            split_grid=image_split_grid,
            fixed_image_size=fixed_image_size,
            patch_size=patch_size,
            merge_size=spatial_merge_size,
            image_mean=image_mean,
            image_std=image_std,
        )
        if tiles is None:
            continue
        num_tokens, _, _ = calculate_vision_tokens(
            num_frames=1,
            height=tiles[0].shape[1],
            width=tiles[0].shape[2],
            patch_size=patch_size,
            spatial_merge_size=spatial_merge_size,
            temporal_patch_size=1,
        )
        processed_images.extend(tiles)
        num_image_tokens.append(num_tokens)
        texts[idx] = None

    if len(num_image_tokens) != len([_ for _ in images if _ is not None]):
        logger.warning("Cannot process all images for sample. Dropping")
        return None

    prompt, completion = prompt_formatter(
        texts,
        num_vision_tokens=num_image_tokens,
        tile_grid=image_split_grid,
        tokenizer=tokenizer,
    )
    prompt_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
    completion_ids = tokenizer.encode(completion, add_bos=False, add_eos=True)
    input_ids = torch.tensor(prompt_ids + completion_ids)
    labels = torch.tensor([IGNORE_INDEX] * len(prompt_ids) + completion_ids)

    special_token_ids = torch.tensor(
        [
            tokenizer.vision_start_id,
            tokenizer.vision_end_id,
            tokenizer.image_id,
            tokenizer.video_id,
        ]
    )
    labels = torch.where(torch.isin(labels, special_token_ids), IGNORE_INDEX, labels)

    return {
        "input_ids": input_ids,
        "labels": labels,
        "positions": torch.arange(len(input_ids)),
        "pixel_values": processed_images,
    }


# ---------------------------------------------------------------------------
# Local VQA loader (prepared parquet shards under ./dataset/vqa).
# ---------------------------------------------------------------------------
_VQA_LOCAL_DIR = "./dataset/vqa"
_VQA_VAL_ROWS_DEFAULT = 1984  # the shipped dataset's val_rows


def vqa_val_rows(path: str = _VQA_LOCAL_DIR) -> int:
    """Rows in the local VQA holdout, for sizing ``validator.steps`` to one pass."""
    manifest = Path(path) / "manifest.json"
    if not manifest.is_file():
        return _VQA_VAL_ROWS_DEFAULT
    return int(json.loads(manifest.read_text())["val_rows"])


def _load_local_vqa(path: str, *, val: bool) -> IterableDataset:
    """Stream the prepared VQA shards from local disk."""
    split = "val" if val else "train"
    shards = sorted(str(p) for p in Path(path).glob(f"{split}/shard-*.parquet"))
    if not shards:
        raise ValueError(
            f"No VQA shards under {path}/{split}. The workshop's VQA dataset is "
            f"downloaded into ./dataset/vqa: check that it is there, and that you are "
            f"running from the repo root."
        )
    ds = load_dataset(
        "parquet", data_files={split: shards}, split=split, streaming=True
    )
    return ds.cast_column("image", HFImage())


def _process_local_vqa_sample(
    sample: dict[str, Any],
    tokenizer: MultiModalTokenizer,
    patch_size: int,
    spatial_merge_size: int,
    image_mean: tuple[float, ...],
    image_std: tuple[float, ...],
    fixed_image_size: int,
    image_split_grid: int,
    prompt_formatter: PromptFormatter,
    **kwargs,
) -> dict[str, Any] | None:
    """Process one prepared VQA row (one question about one image).

    ``texts=[None, question, answer]`` frames the question as the user turn and
    supervises only the answer, which is what makes the model promptable.
    """
    image = sample.get("image")
    question = (sample.get("question") or "").strip()
    answer = (sample.get("answer") or "").strip()
    if image is None or not question or not answer:
        return None
    return _process_mm_sample(
        texts=[None, question, answer],
        images=[image, None, None],
        tokenizer=tokenizer,
        patch_size=patch_size,
        spatial_merge_size=spatial_merge_size,
        image_mean=image_mean,
        image_std=image_std,
        fixed_image_size=fixed_image_size,
        image_split_grid=image_split_grid,
        prompt_formatter=prompt_formatter,
    )


MM_DATASETS = {
    "cauldron-vqa": DatasetConfig(
        path=_VQA_LOCAL_DIR,
        loader=lambda path: _load_local_vqa(path, val=False),
        sample_processor=_process_local_vqa_sample,
    ),
    "cauldron-vqa-val": DatasetConfig(
        path=_VQA_LOCAL_DIR,
        loader=lambda path: _load_local_vqa(path, val=True),
        sample_processor=_process_local_vqa_sample,
    ),
}


def _validate_mm_dataset(
    dataset_name: str, dataset_path: str | None = None
) -> tuple[str, Callable, Callable]:
    if dataset_name not in MM_DATASETS:
        raise ValueError(
            f"Dataset {dataset_name} is not supported by train.smolvlm2.dataset. "
            f"Supported: {list(MM_DATASETS.keys())}"
        )
    config = MM_DATASETS[dataset_name]
    path = dataset_path or config.path
    logger.info(f"Preparing {dataset_name} dataset from {path}")
    return path, config.loader, config.sample_processor


# ---------------------------------------------------------------------------
# Dataset + dataloader (prompt-formatter path; SigLIP fixed tiles).
# ---------------------------------------------------------------------------
class SmolVLM2VQADataset(IterableDataset, Stateful):
    """Streaming VQA dataset producing per-sample {input_ids, labels, pixel_values}."""

    def __init__(
        self,
        dataset_name: str,
        dataset_path: str | None,
        tokenizer: MultiModalTokenizer,
        batch_size: int,
        seq_len: int,
        patch_size: int,
        spatial_merge_size: int,
        image_mean: tuple[float, ...],
        image_std: tuple[float, ...],
        fixed_image_size: int,
        image_split_grid: int,
        prompt_formatter: PromptFormatter,
        packing_buffer_size: int,
        dp_rank: int = 0,
        dp_world_size: int = 1,
        infinite: bool = False,
    ) -> None:
        dataset_name = dataset_name.lower()
        path, dataset_loader, self.sample_processor = _validate_mm_dataset(
            dataset_name, dataset_path
        )
        ds = dataset_loader(path)
        self._data = split_dataset_by_node(ds, dp_rank, dp_world_size)

        self._tokenizer = tokenizer
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.patch_size = patch_size
        self.spatial_merge_size = spatial_merge_size
        self.image_mean = image_mean
        self.image_std = image_std
        self.fixed_image_size = fixed_image_size
        self.image_split_grid = image_split_grid
        self.prompt_formatter = prompt_formatter
        self.enable_packing = packing_buffer_size > 0
        if self.enable_packing:
            self.packer = MMSamplePacker(
                max_seq_length=seq_len,
                buffer_size=packing_buffer_size,
                batch_size=batch_size,
            )
        self.infinite = infinite
        self._sample_idx = 0
        self._hf_state_restored = False

    def __iter__(self):
        while True:
            for sample in self._get_data_iter():
                self._sample_idx += 1
                processed = self.sample_processor(
                    sample=sample,
                    tokenizer=self._tokenizer,
                    patch_size=self.patch_size,
                    spatial_merge_size=self.spatial_merge_size,
                    image_mean=self.image_mean,
                    image_std=self.image_std,
                    fixed_image_size=self.fixed_image_size,
                    image_split_grid=self.image_split_grid,
                    prompt_formatter=self.prompt_formatter,
                )
                if processed is None:
                    continue
                if processed["input_ids"].shape[0] > self.seq_len:
                    logger.warning(
                        f"Sample length {processed['input_ids'].shape[0]} > "
                        f"{self.seq_len=}. Skip"
                    )
                    continue
                if self.enable_packing:
                    self.packer.add_sample(processed)
                    if self.packer.has_batch_ready():
                        batch = self.packer.get_next_batch()
                        if batch:
                            yield from batch
                else:
                    yield processed

            if self.enable_packing:
                self.packer.flush()
                while self.packer.has_batch_ready():
                    yield from self.packer.get_next_batch()
                while self.packer.packed_samples:
                    yield self.packer.packed_samples.popleft()

            if not self.infinite:
                break
            self._sample_idx = 0

    def _get_data_iter(self):
        if self._hf_state_restored:
            self._hf_state_restored = False
            return iter(self._data)
        if isinstance(self._data, Dataset):
            if self._sample_idx >= len(self._data):
                return iter([])
            return iter(self._data.select(range(self._sample_idx, len(self._data))))
        it = iter(self._data)
        if self._sample_idx > 0:
            logger.info(f"Skipping {self._sample_idx} samples to resume from checkpoint")
            for _ in range(self._sample_idx):
                next(it)
        return it

    def load_state_dict(self, state_dict):
        self._sample_idx = state_dict["sample_idx"]
        if "hf_dataset_state" in state_dict and hasattr(self._data, "load_state_dict"):
            self._data.load_state_dict(state_dict["hf_dataset_state"])
            self._hf_state_restored = True

    def state_dict(self):
        state = {"sample_idx": self._sample_idx}
        if hasattr(self._data, "state_dict"):
            state["hf_dataset_state"] = self._data.state_dict()
        return state


class MMDataLoader(ParallelAwareDataloader):
    """SmolVLM2 VQA dataloader (fixed-tile SigLIP, prompt-formatter supervision)."""

    @dataclass(kw_only=True, slots=True)
    class Config(ParallelAwareDataloader.Config):
        dataset: str = "cauldron-vqa"
        """Dataset name (cauldron-vqa / cauldron-vqa-val)."""

        infinite: bool = True
        """Whether to loop the dataset infinitely."""

        packing_buffer_size: int = 0
        """Set >0 to enable sample packing."""

        max_images_per_batch: int
        """Max images (tiles) per batch; the collator drops samples above it."""

        patch_size: int
        temporal_patch_size: int
        spatial_merge_size: int
        min_pixels: int
        max_pixels: int
        image_mean: tuple[float, ...]
        image_std: tuple[float, ...]

        fixed_image_size: int | None = None
        """Resize every tile to this many pixels per side (SigLIP fixed input)."""

        image_split_grid: int = 1
        """Tiles per dimension + one global thumbnail (any-resolution scheme)."""

        prompt_formatter: PromptFormatter | None = None
        """Formatter that supervises only the completion; required here."""

        build_mrope_positions: bool = False

    def __init__(
        self,
        config: Config,
        *,
        dp_world_size: int,
        dp_rank: int,
        tokenizer: MultiModalTokenizer,
        seq_len: int,
        local_batch_size: int,
        **kwargs,
    ):
        tiles_per_image = (
            config.image_split_grid**2 + 1 if config.image_split_grid > 1 else 1
        )
        min_images_per_batch = tiles_per_image * local_batch_size
        if config.max_images_per_batch < min_images_per_batch:
            logger.warning(
                f"max_images_per_batch={config.max_images_per_batch} < "
                f"{min_images_per_batch} = {tiles_per_image} tiles * "
                f"local_batch_size={local_batch_size}; samples will be dropped."
            )

        dataset = SmolVLM2VQADataset(
            dataset_name=config.dataset,
            dataset_path=config.dataset_path,
            tokenizer=tokenizer,
            batch_size=local_batch_size,
            seq_len=seq_len,
            patch_size=config.patch_size,
            spatial_merge_size=config.spatial_merge_size,
            image_mean=config.image_mean,
            image_std=config.image_std,
            fixed_image_size=config.fixed_image_size,
            image_split_grid=config.image_split_grid,
            prompt_formatter=config.prompt_formatter,
            packing_buffer_size=config.packing_buffer_size,
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
            infinite=config.infinite,
        )

        collate_fn = MultiModalCollator(
            batch_size=local_batch_size,
            seq_len=seq_len,
            max_images_per_batch=config.max_images_per_batch,
            patch_size=config.patch_size,
            temporal_patch_size=config.temporal_patch_size,
            spatial_merge_size=config.spatial_merge_size,
            tokenizer=tokenizer,
            build_mrope_positions=config.build_mrope_positions,
        )

        super().__init__(
            dataset,
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
            num_workers=config.num_workers,
            persistent_workers=config.persistent_workers,
            pin_memory=config.pin_memory,
            prefetch_factor=config.prefetch_factor,
            batch_size=local_batch_size,
            collate_fn=collate_fn,
        )
