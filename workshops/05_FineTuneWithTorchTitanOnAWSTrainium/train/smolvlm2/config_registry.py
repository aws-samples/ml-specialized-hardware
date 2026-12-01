# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Trainer configs for fine-tuning SmolVLM2 on visual question answering.

The training data is the Cauldron VQA mix under ``./dataset/vqa``; see ``_DATASET``
for why VQA rather than captioning.

By default every parameter is trainable -- vision tower, connector and text
decoder -- so the vision tower adapts to the VQA data rather than only
the projection learning to speak to a frozen decoder. Set ``SMOLVLM2_LORA=1``
for the cheaper alternative: LoRA adapters on the decoder's attention
projections with the tower frozen (see ``_lora_converters``).
"""

import os

from ..checkpoint import NeuronCheckpointManager
from ..compile_support import register_neuron_rms_norm_decomposition

# Register the aten._fused_rms_norm decomposition into torch-neuronx's compile table
# before any torch.compile(backend="neuron"); importing this config module (which
# ConfigManager does for --module train.smolvlm2) is enough. Harmless off-Neuron.
register_neuron_rms_norm_decomposition()
from torchtitan.components.lora import _make_frozen_config, LoRAConverter
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optimizer import LRSchedulersContainer
from ..metrics import NeuronMetricsProcessor
from torchtitan.components.optimizer import default_adamw
from torchtitan.components.tokenizer import MultiModalTokenizer
from ..profiling import NeuronProfiler
from ..validate import NeuronValidator
from torchtitan.config import (
    ParallelismConfig,
    TrainingConfig,
)
from torchtitan.distributed.activation_checkpoint import SelectiveAC
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.trainer import Trainer

from .dataset import MMDataLoader, vqa_val_rows

from . import (
    IMAGE_SIZE,
    MERGE_SIZE,
    model_registry,
    PATCH_SIZE,
    SMOLVLM2_SPECIAL_TOKENS,
    SPLIT_GRID,
    TILES_PER_IMAGE,
)
from .prompt import format_smolvlm2_prompt

# Built into the container image in <workshop>/base_model, one level above this code
# folder (the working directory the launchers cd into).
_HF_ASSETS_PATH = "../base_model"

# Env-overridable because it must feed *two* places -- the training config and the
# dataloader's ``max_images_per_batch`` -- and moving only one silently changes the
# effective batch. Passing ``--training.local_batch_size`` on the command line does
# exactly that: it overrides the training config while the tile cap stays behind, and
# the collator then *drops* the excess samples (see ``_dataloader``). Set
# ``SMOLVLM2_LOCAL_BATCH_SIZE`` instead, which keeps the two derived from one number.
#
# 8 is the ceiling at the default 5 tiles. At ``SMOLVLM2_SPLIT_GRID=1`` **24 is the
# better value for any wall-clock budget** and the default only stays 8 for fidelity to
# the numbers the optimization campaign was measured on: 17.86 GiB (74.4%) and 0.983
# s/step, i.e. 24.3 samples/s/rank against batch 8's 18.1 (+34%), so 450 steps put
# 43,200 samples through where a 400-step batch-8 run manages 12,800. Held-out loss
# 3.0041 against 3.0844, at **unchanged lr** -- see ``_LR``, where raising it to match
# is measured to lose badly. An earlier "batch 16 is a wash, +10.3% tps cancelled by
# worse loss per token" reading does not survive this: it extrapolated from a run whose
# lr had been raised too.
_LOCAL_BATCH_SIZE = int(os.getenv("SMOLVLM2_LOCAL_BATCH_SIZE", "8"))

# 512 rather than 1024 wherever the vision tokens leave room for it: measured -23.3%
# step time and -28% peak HBM for no cost in loss (paired delta +0.0005 nats, 2se
# 0.0043 over 71 matched steps of two 1400-step runs), with zero samples dropped.
# Most of what it removes is padding, which is why ``tps`` *falls* 35% while the run
# gets 30% faster -- that metric has seq_len in its numerator, so judge this by step
# time or samples/s, never tps. Two constraints set the value:
#
# * The fused NKI SDPA requires ``seq_len % 512 == 0`` in *both* directions, so 512 is
#   the floor. 256 silently drops to the naive decomposition and is slower, not faster.
# * A sample longer than seq_len is dropped outright (``mm_datasets.py:406``), and the
#   vision tokens are an unavoidable floor of ``TILES_PER_IMAGE * 64``. At 1 tile that
#   is 64, leaving ~430 positions for the question and answer; at 5 tiles it is 320 and
#   the margin is thin enough that long questions would start being thrown away. So this
#   tracks the tile count instead of being applied unconditionally.
# ``or`` rather than a getenv default so that an exported-but-empty value falls back
# too, which is what ``SMOLVLM2_SEQ_LEN="${SMOLVLM2_SEQ_LEN:-}"`` in a launcher yields.
_SEQ_LEN = int(
    os.getenv("SMOLVLM2_SEQ_LEN") or ("512" if TILES_PER_IMAGE == 1 else "1024")
)

# ---- Dataset.
#
# ``cauldron-vqa`` is the only dataset ``dataset.py`` registers (``MM_DATASETS``). It is
# the right choice because a *promptable* model is the goal: a captioning set carries the
# same implicit question in every sample, so the constant instruction is masked out of
# the labels and the model correctly learns to ignore it and predict P(caption | image).
# ``cauldron-vqa`` varies the question per sample, which is the only fix. See
# ``_process_cauldron_sample``.
#
# The held-out split is ``f"{name}-val"``, so the validation dataloader below derives its
# dataset from this rather than repeating it.
_DATASET = "cauldron-vqa"

# ---- LoRA, off by default.
#
# The speedup comes from *freezing*, not from the adapters. A full step is 3x
# forward (fwd + dgrad + wgrad); with every vision parameter frozen and nothing
# trainable below the connector, autograd stops at the connector's input and the
# tower's backward disappears entirely -- it becomes forward-only. At 1 tile /
# batch 8 that takes the step from 12.64 TFLOP to ~7.6, i.e. ~1.7x, of which
# plain freezing is 1.37x and skipping wgrad on the adapted Linears is the rest.
#
# ``rank=128`` rather than the usual 8. ``lora_b`` contracts over ``rank`` and
# the PE array is 128 wide, so *every* rank <= 128 pays for a padded 128-deep
# contraction: rank 8 would cost the same wall clock and give 16x less adapter
# capacity. On this hardware a small rank is pure waste, which inverts the usual
# GPU advice. Above 128 the cost is real (two 128-tiles instead of one).
# ``alpha == rank`` so the adapter scaling is 1.0.
#
# Only the attention projections are adapted. The three FFN Linears are 2/3 of
# the per-layer adapter cost (6336r of 9600r) and attention is where LoRA is
# normally sufficient; add ``w1,w2,w3`` via SMOLVLM2_LORA_TARGETS if quality
# needs it. Note LoRAConverter wraps every *non*-target Linear in FrozenConfig,
# so naming only decoder modules is what freezes the tower -- the vision tower
# uses disjoint names (q_proj/fc1/...), so there is no accidental overlap.
_LORA = os.getenv("SMOLVLM2_LORA", "0") == "1"
_LORA_RANK = int(os.getenv("SMOLVLM2_LORA_RANK", "128"))
_LORA_ALPHA = float(os.getenv("SMOLVLM2_LORA_ALPHA", str(_LORA_RANK)))
_LORA_TARGETS = [
    t for t in os.getenv("SMOLVLM2_LORA_TARGETS", "wq,wkv,wo").split(",") if t
]
# Adapters are zero-initialised (``lora_b`` is ``zeros_``), so they train from
# nothing and want a larger lr than the 5e-5 that merely nudges pretrained
# weights.
_LORA_LR = float(os.getenv("SMOLVLM2_LORA_LR", "2e-4"))

# An env var and not a CLI flag, for the same reason as the batch size: ``lr`` lives
# inside ``param_groups[0].optimizer_kwargs``, a plain dict, which the config CLI
# cannot address -- ``--optimizer.lr`` fails with "Unrecognized options" and takes the
# whole run down with exit code 2.
#
# **5e-5 is a ceiling, not a starting point.** Raising it loses monotonically on
# held-out loss, measured 2026-09-08 at 1 tile / seq 512 / NGPU=4 (val@1 is ~4.31 for
# every batch size, so these are directly comparable):
#
#   batch 8,  5e-5, 400 steps, 12,800 samples   3.0844
#   batch 24, 5e-5, 450 steps, 43,200 samples   3.0041   <- best
#   batch 8,  2e-4, 1000 steps, 32,000 samples  3.2757
#   batch 24, 6e-4, 450 steps, 43,200 samples   3.5632
#
# 1000 steps at 2e-4 is worse than *200* at 5e-5. The tempting argument for raising it
# -- AdamW's per-element update is about the lr, so weight travel goes as
# ``steps * lr``, and 400 steps at 5e-5 is only ~0.01 against parameters of magnitude
# 0.02-0.05 -- is correct about displacement and wrong about quality: the hotter runs
# moved much further and landed somewhere worse. Distance is not progress.
#
# The failure signature is grad_norm **collapsing**, not climbing, which is the
# opposite of what one watches for. At 6e-4 it went 23.7 at step 1 to 1.1-1.4 for the
# next 400 while loss sat at 3.5-3.9; healthy runs bounce in 2.5-7.6. At 2e-4 the
# train loss was *ahead* of baseline at step 50 while warmup was still ramping, then
# jumped 3.21 -> 3.59 the step full lr landed and never recovered. LR decay repairs
# some of it (2e-4: 3.6130 at step 250 -> 3.2757 at 1000) but never catches up.
#
# So do NOT scale this with the batch size; linear scaling is refuted here even though
# grad_norm really does fall to 3.8-4.0 at batch 24 from 5.6-7.6 at 8. The larger batch
# pays off as *more data per unit wall clock*, at unchanged lr.
_LR = float(os.getenv("SMOLVLM2_LR") or (_LORA_LR if _LORA else 5e-5))


def _model_spec_256m():
    """``model_registry("256M")``, with LoRA applied when SMOLVLM2_LORA=1.

    Neither explicit freeze is redundant with LoRAConverter, which only walks
    ``Linear.Config``:

    - ``vision_encoder`` -- the tower's 25 LayerNorms would stay trainable, and a
      single trainable parameter deep in the tower forces dgrad through all of
      it, which is exactly the cost this is meant to avoid. Wrapping the subtree
      in ``FrozenConfig`` calls ``requires_grad_(False)`` on the built module and
      catches everything.
    - ``tok_embeddings`` -- an Embedding, so also invisible to the converter. Left
      trainable it is 28.4M of 43.2M trainable parameters, i.e. two thirds of the
      run would not be LoRA at all. Worse, ``lm_head`` *is* a Linear and does get
      frozen, and the two are untied here, so the input embedding would drift at
      lr 2e-4 with no way for the output head to follow.

    The 61 RMSNorm gains (35k parameters) stay trainable, which is common
    practice alongside LoRA and too small to matter either way.
    """
    spec = model_registry(
        "256M",
        converters=(
            [
                LoRAConverter.Config(
                    rank=_LORA_RANK,
                    alpha=_LORA_ALPHA,
                    target_modules=_LORA_TARGETS,
                )
            ]
            if _LORA
            else None
        ),
    )
    if _LORA:
        spec.model.vision_encoder = _make_frozen_config(spec.model.vision_encoder)
        spec.model.tok_embeddings = _make_frozen_config(spec.model.tok_embeddings)
    return spec


def _dataloader(
    dataset: str, *, local_batch_size: int, **kwargs
) -> MMDataLoader.Config:
    """Visual-question-answering dataloader matching the vision tower's fixed geometry.

    ``fixed_image_size`` is what makes SigLIP usable here: its position
    embedding has exactly ``(512/16)^2 = 1024`` entries, so every tile must
    arrive as 512x512. Together with ``image_split_grid`` that fixes
    ``pixel_values`` at ``(TILES_PER_IMAGE * local_batch_size, 1024, 768)`` and
    the vision token count at ``TILES_PER_IMAGE * 64`` per image, which is what
    keeps the graph static on AWS Trainium.

    ``max_images_per_batch`` is derived rather than guessed: it counts tiles, not
    source images, and the collator *drops samples* once the batch exceeds it, so
    anything below ``TILES_PER_IMAGE * local_batch_size`` would silently throw
    away data on every step.

    ``min_pixels``/``max_pixels`` are unused once ``fixed_image_size`` is set, but
    the config requires them.
    """
    return MMDataLoader.Config(
        dataset=dataset,
        max_images_per_batch=TILES_PER_IMAGE * local_batch_size,
        patch_size=PATCH_SIZE,
        temporal_patch_size=1,
        spatial_merge_size=MERGE_SIZE,
        fixed_image_size=IMAGE_SIZE,
        image_split_grid=SPLIT_GRID,
        prompt_formatter=format_smolvlm2_prompt,
        min_pixels=IMAGE_SIZE**2,
        max_pixels=IMAGE_SIZE**2,
        image_mean=(0.5, 0.5, 0.5),
        image_std=(0.5, 0.5, 0.5),
        **kwargs,
    )


def smolvlm2_debugmodel() -> Trainer.Config:
    """Smoke test: 2+2 layers on the VQA shards in ./dataset/vqa, no HF weights."""
    spec = model_registry("debugmodel")
    return Trainer.Config(
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(spec),
            ),
        ),
        hf_assets_path=_HF_ASSETS_PATH,
        tokenizer=MultiModalTokenizer.Config(**SMOLVLM2_SPECIAL_TOKENS),
        metrics=NeuronMetricsProcessor.Config(log_freq=1),
        profiler=NeuronProfiler.Config(),
        model_spec=spec,
        dataloader=_dataloader(_DATASET, local_batch_size=1),
        optimizer=default_adamw(lr=1e-4),
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=2,
            decay_ratio=0.8,
            decay_type="linear",
            min_lr_factor=0.0,
        ),
        training=TrainingConfig(
            local_batch_size=1,
            # Pinned at 1024 rather than following _SEQ_LEN: this runs at the default
            # 5 tiles, where 320 vision tokens plus markers leave little room at 512,
            # and a dropped sample would make the smoke test train on nothing.
            seq_len=1024,
            steps=10,
        ),
        checkpoint=NeuronCheckpointManager.Config(
            interval=10,
            last_save_model_only=False,
        ),
        activation_checkpoint=SelectiveAC.Config(),
    )


def smolvlm2_256m() -> Trainer.Config:
    """Fine-tune the full 256M model on visual question answering from HF weights.

    ``seq_len`` comes from ``_SEQ_LEN``, i.e. 512 at one tile and 1024 above it. A
    sample costs ``TILES_PER_IMAGE * 64`` vision tokens plus ~30 tokens of tile
    markers and chat framing, and both datasets' targets are short, so most of the
    sequence is padding either way.

    lr 5e-5 rather than a from-scratch 5e-3: this is a fine-tune, and the vision
    tower in particular is easy to wreck. FSDP2 only -- see
    ``parallelize_smolvlm2`` for why TP and CP are rejected.

    ``local_batch_size=8`` with activation checkpointing *off* is what fills a
    Trainium2 core: measured on 4 cores at 83% of HBM and 3435 tps, against 28%
    and 2530 tps for batch 4 with selective checkpointing. Recomputation is the
    wrong trade here because most of the step is the vision tower running over
    ``TILES_PER_IMAGE * 1024`` patches per sample, and there is memory to simply
    keep those activations. Batch 10, or batch 8 with checkpointing on, both run
    out of HBM, so this is the ceiling rather than a round number.

    **That ceiling is a function of the tile count, not of the model.** Both limits
    scale with ``TILES_PER_IMAGE``: HBM, because the tower's activations dominate,
    and the NKI SDPA forward's ``B*H <= 512``, where ``B*H = local_batch_size *
    TILES_PER_IMAGE * 12`` (exceeding it silently falls back to the naive
    decomposition). At 5 tiles that is 480 for batch 8 and 540 for batch 9. At
    ``SMOLVLM2_SPLIT_GRID=1`` it is 12 per sample, so the attention limit moves to
    batch 42 and HBM drops to 10.22 GiB -- which is why the batch size is a knob here
    rather than the constant 8 it used to be.
    """
    spec = _model_spec_256m()
    return Trainer.Config(
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(spec),
            ),
        ),
        hf_assets_path=_HF_ASSETS_PATH,
        tokenizer=MultiModalTokenizer.Config(**SMOLVLM2_SPECIAL_TOKENS),
        metrics=NeuronMetricsProcessor.Config(log_freq=10),
        profiler=NeuronProfiler.Config(),
        model_spec=spec,
        dataloader=_dataloader(_DATASET, local_batch_size=_LOCAL_BATCH_SIZE),
        optimizer=default_adamw(lr=_LR),
        lr_scheduler=LRSchedulersContainer.Config(warmup_steps=100),
        training=TrainingConfig(
            local_batch_size=_LOCAL_BATCH_SIZE,
            seq_len=_SEQ_LEN,
            steps=2000,
        ),
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=-1,
            # The 0.2.2-derived model params are plain tensors, not distributed onto
            # the SPMD mesh, so the default full-DTensor "spmd_types" backend (which
            # requires distribute_module first) rejects them. Use the legacy FSDP2
            # path, which is what this model was written for.
            spmd_backend="partial_dtensor",
        ),
        validator=NeuronValidator.Config(
            # Off by default, on with --validator.enable. Train loss cannot decide
            # between two *different* training recipes -- LoRA against a full
            # fine-tune, one vision tile against five -- because each recipe's loss
            # is measured on whatever it happens to be fitting. Those comparisons
            # need this. Left off because it is not free: an extra ~5% wall clock,
            # plus one additional compile for the eval/no_grad graph, and every
            # throughput number on record was measured without it.
            enable=False,
            # freq/steps are set from the measured cost of one eval, which is
            # **9.9 s fixed + 0.169 s per step** at one tile / batch 8 / seq 512 on
            # 4 ranks (fitted from two runs at steps=5 and steps=25). The fixed part
            # dominates because the validator rebuilds its dataloader on every call
            # (``NeuronValidator.validate``), which reopens streaming shards over the
            # network. So evals want to be *few and large*: 8 evals of 50 steps costs
            # 147 s where 15 of 25 costs 212 s and returns half as many samples.
            # Training steps themselves are unaffected -- 0.449 s/step with validation
            # enabled against the 442.7 ms baseline, so the cost is purely additive.
            #
            # 200/50 is ~147 s on top of a 619 s 1400-step run (+24%) for 8 points
            # (should_validate also fires at step 1) of 1600 samples each.
            #
            # Keep freq a multiple of metrics.log_freq (10 here, often 20 from the
            # command line). log_validation resets ntokens_since_last_log and
            # time_last_log (torchtitan ``components/metrics.py:574``), so a validation
            # landing mid-window would truncate the next reported training tps rather
            # than corrupt it.
            freq=200,
            # 50 steps = 1600 samples per eval at local_batch_size 8 on 4 ranks.
            # Sized for the comparison this exists to serve rather than for an
            # absolute perplexity: the sample order is deterministic (no shuffle,
            # shards are walked front to back, and the Cauldron turn is picked by
            # CRC rather than at random), so two runs see byte-identical val batches
            # and can be differenced *paired*, where most of the noise cancels.
            # Raising this is nearly free next to raising freq.
            #
            # The VQA holdout is finite, so the step count is derived from the
            # manifest instead of fixed: past one pass the shards wrap and re-score
            # rows already counted, which costs time without adding information.
            # Assumes 4 ranks, as every measurement in this file does.
            steps=vqa_val_rows() // (_LOCAL_BATCH_SIZE * 4),
            # 2 workers rather than the 4 training uses: the validator rebuilds this
            # dataloader on every call (``NeuronValidator.validate``), so worker spawn
            # and teardown is paid 8 times in a 1400-step run at freq=200 (steps 1,
            # 200, 400, ..., 1400).
            dataloader=_dataloader(
                f"{_DATASET}-val",
                local_batch_size=_LOCAL_BATCH_SIZE,
                num_workers=2,
                prefetch_factor=2,
            ),
        ),
        checkpoint=NeuronCheckpointManager.Config(
            # Enabled here rather than left to the command line: without it the
            # pretrained weights below are silently ignored and this becomes a
            # from-scratch run, which is not what this config is for.
            enable=True,
            interval=500,
            # CheckpointManager requires an absolute path. The launcher runs from
            # the checkout root, which is what _HF_ASSETS_PATH is relative to.
            initial_load_path=os.path.abspath(_HF_ASSETS_PATH),
            initial_load_in_hf=True,
            initial_load_model_only=True,
        ),
        activation_checkpoint=None,
    )
