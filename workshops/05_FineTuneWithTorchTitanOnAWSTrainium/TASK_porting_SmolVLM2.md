<!-- Copyright (c) 2026 Amazon.com and Affiliates. -->
<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Porting a model to AWS Trainium (Neuron) with torchtitan — guide for Claude

You are helping a workshop participant **port a new model to run and fine-tune on AWS
Trainium**, using **public torchtitan 0.3.0** (installed as a normal pip package) plus a
small **out-of-tree package** that holds all the Neuron-specific code. A reference port
already exists in `train/` (a SmolVLM2 vision-language model and a llama3 text
model). Your job is to help the participant add a *new* model the same way, get it
training on Neuron, and fine-tune it.

Read `train/smolvlm2/` and `train/llama3/` first — they are the worked
examples you will imitate.

---

## The three golden rules (do not break these)

1. **Never edit torchtitan.** It is a pinned pip install in site-packages
   (`/opt/venv/.../site-packages/torchtitan`, v0.3.0). All new code goes in
   `train/`. If something in torchtitan seems to need changing, subclass it or
   reuse it from the out-of-tree package instead.
2. **No runtime monkeypatching / shims.** Use torchtitan's real extension points:
   the `--module` mechanism, `model_registry()` returning a `ModelSpec`, `config_registry`
   functions returning a `Trainer.Config`, and **subclassing** components
   (`CheckpointManager`, `Validator`, `Profiler`) via their nested `Config`. The one
   sanctioned exception already done for you: registering the RMSNorm decomposition into
   *torch-neuronx's own* compile table (that is compiler configuration, not a torchtitan
   patch — see `train/compile_support.py`).
3. **Reuse before you write.** torchtitan ships llama3/qwen3/flux/etc. and shared building
   blocks (`TransformerBlock`, `make_gqa_config`, `make_ffn_config`, `RMSNorm`,
   `ScaledDotProductAttention`, `CosSinRoPE`, `MultiModalCollator`, text datasets). For a
   text model that is llama-like, **reuse `torchtitan.models.llama3` and just swap
   attention/RoPE** (that is exactly what `train/llama3` does). Only hand-assemble
   layers when the architecture genuinely differs.

---

## How torchtitan loads out-of-tree code

`torchtitan.train` takes `--module <pkg> --config <fn>`. `--module` accepts a
**fully-qualified path**, so `--module train.mymodel` imports
`train/mymodel/config_registry.py`, then calls `<--config>()` which must return a
`Trainer.Config`. `config.build()` constructs the trainer. Registering the model happens at
import time in `train/mymodel/__init__.py` via `model_registry(flavor) -> ModelSpec`.

The launcher `train/run_neuron.sh` sets `PYTHONPATH` to the package's parent and the
Neuron env, then runs torchrun. Use it: `MODULE=train.mymodel CONFIG=mymodel_...
./train/run_neuron.sh ...`.

---

## The Neuron gap checklist — every model needs these

These are the things stock torchtitan does NOT do on Neuron. The reference port already
solves each; copy the approach.

1. **Attention = `sdpa`.** FlexAttention builds its block mask under `torch.compile` →
   inductor, which has **no backend for the `neuron` device** (`assert scheduling_ctor`
   crash). `varlen` recompiles every step (dynamic `cu_seqlens`). Only
   `ScaledDotProductAttention` keeps a static shape and maps to a fused NKI kernel.
   0.3.0 **rejects `sdpa` for language models** in `get_attention_config`, so build
   `ScaledDotProductAttention.Config()` **directly** (see `_inner_attention` in
   `train/smolvlm2/__init__.py`, or the `_neuronize` swap in
   `train/llama3/config_registry.py`). Trade-off: sdpa attends across packed
   document boundaries — accepted for Neuron.
2. **RoPE = `CosSinRoPE` (real), not `ComplexRoPE`.** neuronx-cc rejects complex dtypes.
   `CosSinRoPE.Config` has identical fields, so copy them across — but set
   `scaling="none"` (CosSinRoPE has no `"llama"` long-context scaling; it raises).
3. **RMSNorm decomposition.** `aten._fused_rms_norm` is "marked illegal" under the Neuron
   compile backend. Import + call `register_neuron_rms_norm_decomposition()` from
   `train/compile_support.py` at the top of your `config_registry.py` (already done
   in the examples). Needed even on torch-neuronx 2.14.
4. **FSDP backend = `partial_dtensor`.** Set `ParallelismConfig(...,
   spmd_backend="partial_dtensor")`. The default `spmd_types`/`full_dtensor` path requires
   params to already be DTensors on the SPMD mesh (`distribute_module`); hand-assembled or
   0.2.2-derived models have plain-tensor params and fail with *"all parameters must be
   DTensors"*. (0.3.0's own llama3 works under `spmd_types` because its model is SPMD-ready;
   a reused-verbatim llama3 may too — if you get the DTensor error, switch to
   `partial_dtensor`.) In `parallelize.py`, resolve the mesh with `resolve_fsdp_mesh` only
   under the DTensor backends, else `get_mesh(["fsdp"])` — see `train/smolvlm2/parallelize.py`.
5. **Checkpoint = `NeuronCheckpointManager`.** Loading pretrained weights (and saving) uses
   DCP object-collectives that the Trainium SDMA engine rejects at NGPU=4
   (*"invalid input block size … NRT EXECUTION FAILED"*). `train/checkpoint.py`
   routes DCP's coordination through a gloo group. Wire `checkpoint=NeuronCheckpointManager.Config(...)`.
6. **Validation = `NeuronValidator`** (only if your batch has non-tensor values, i.e. any
   multimodal or `special_tokens` model). 0.3.0's `trainer.py` guards its batch device-move
   with `isinstance(Tensor)` but `Validator.validate` does not, so `v.to()` crashes on a
   `None`/dict. `train/validate.py` mirrors `validate()` with that one guard. Wire
   `validator=NeuronValidator.Config(...)`. Pure text models don't need this.
7. **Env:** `NEURON_LOGICAL_NC_CONFIG=2` (torch-neuronx 2.14 on trn2), the compiler flags,
   and `--compile.components model` (compile the model, **not** the loss). The launcher
   sets all of this.

---

## 0.3.0 API map (names that moved vs older torchtitan / HF assumptions)

| need | 0.3.0 location / form |
|---|---|
| `Embedding`, `Linear` | `torchtitan.models.common` (moved out of `nn_modules`; `GELU`/`LayerNorm`/`RMSNorm` stayed) |
| checkpoint manager | `torchtitan.components.checkpointer` (package: `base`, `dcp`) — not `components.checkpoint` |
| activation checkpoint | `ActivationCheckpointingConfig` / `SelectiveAC.Config()` in `torchtitan.distributed.activation_checkpoint`; `"none"` → `None`; apply via `ac_config.build(...).apply(model)` |
| loss | `ChunkedLossWrapper.Config(loss_fn=CrossEntropyLoss.Config(global_vocab_size=decoder_vocab_size(spec)))` — build the `model_spec` first to get the vocab size |
| LR scheduler container | `torchtitan.components.optimizer` (not `components.lr_scheduler`) |
| frozen params (LoRA) | `_make_frozen_config(cfg)` (public `FrozenConfig` was dropped) |
| fsdp mesh | `resolve_fsdp_mesh(parallel_dims)` from `torchtitan.distributed.full_dtensor`, pass `dp_mesh_dims=` to `apply_fsdp_to_decoder` |
| set the lr | it's nested in `optimizer_kwargs` — expose an env var in your config; `--optimizer.lr` does NOT work |

---

## Pitfalls that will waste your time (avoid these)

- **`import torch` FIRST.** Importing `torchtitan.models.common` before torch triggers a
  circular import (spmd_types → torch → torch-neuronx auto-load → fsdp → spmd_types). The
  real launcher is fine (torchrun imports torch first); it only bites in ad-hoc `python -c`
  checks — so start those with `import torch`.
- **CPU `model.build()` passing means almost nothing.** The failures that cost the most —
  the `fsdp` mesh name, the DTensor/`partial_dtensor` issue, the validation `.to()` crash —
  only appear **on the device, at parallelize/train/validate time**. Test on-device early
  with a tiny/short config; don't trust a green CPU import.
- **Iterate on the first error only.** Each device run surfaces one gap; read the top
  traceback frame, fix that, rerun. Don't speculatively fix many things at once.
- **Reused `dump_folder` silently trains from random init** (the checkpoint manager skips
  the HF load). The tell is the **step-1 loss**: a correctly-loaded pretrained model has a
  low, reproducible step-1 loss; random init is much higher. Always use a fresh dump folder,
  and treat a matching step-1 loss as your "weights loaded + numerics correct" signal.
- **Judge speed by `samples/s`, not `tps`.** `tps` counts padding; sequence-length changes
  move it opposite to real throughput.
- **The 60-second core hold.** After a run exits, the NeuronCores stay busy ~60 s; relaunch
  too fast and you get `ret=-16`. Wait, then retry.
- **Don't set `--training.local_batch_size` for the VLM** if the config derives a tile cap
  from it — set the batch via the model's env var so the two stay consistent.
- **Compile the model only** (`--compile.components model`). Compiling the loss adds a
  Neuron-specific wrinkle you don't need.
- **Keep `--validator.freq` a multiple of `--metrics.log_freq`** (validation resets the
  throughput counters).
- **Warm NEFF cache is config-specific.** The shipped `../neff-cache/` hits only for the exact
  canonical config (tiles, batch, seq, compile flags, compiler version). Any change → a
  clean recompile (correct, just slower). That's expected, not a bug.

---

## Recommended workflow for the port

1. Copy `train/smolvlm2` (VLM) or `train/llama3` (text) to
   `train/<newmodel>/` as a starting skeleton.
2. Point `hf_assets_path` at the HF weights + tokenizer. The image ships SmolVLM2-256M in
   `../base_model` and Qwen2-VL-2B-Instruct in `../qwen2_vl`; any other model you
   download yourself (`hf download <repo> --local-dir ./assets/hf/<Model>`). For the data,
   reuse a torchtitan text dataset, or for multimodal the VQA shards in `./dataset/vqa`
   through the self-contained `dataset.py`.
3. Fix imports and dims for the new architecture; keep attention=sdpa, rope=CosSinRoPE.
4. Wire `config_registry.py`: `NeuronCheckpointManager`, `NeuronValidator` (if MM),
   `spmd_backend="partial_dtensor"`, the RMSNorm registration import, loss/optimizer/lr.
5. **Run a 2-step debug config on-device** (`--training.steps 2 --metrics.log_freq 1`,
   `--compile.enable --compile.backend neuron --compile.components model`). Fix errors one at
   a time. Confirm a sane, reproducible step-1 loss.
6. Add `--validator.enable` and confirm validation runs.
7. Scale up (batch, steps) and fine-tune. Save the warm NEFF cache for reuse.

Run everything from the workshop root so `./dataset/*`, `../<model>` and the launcher's
`PYTHONPATH` resolve.

---

## Small models to suggest (similar in spirit to SmolVLM2, all fine-tunable on one trn2)

Pick based on appetite. All are < ~1B params and reuse code you already have.

1. **SmolVLM2-500M-Video-Instruct** (`HuggingFaceTB`). The bigger sibling of the reference
   model — same SigLIP-tower + text-decoder recipe. **Lowest-risk port:** reuse
   `train/smolvlm2` almost verbatim, bump the flavor dims and point at the 500M
   weights. Keeps the vision-language flavor. Best "do what we just did, slightly bigger".

2. **SmolLM2-360M-Instruct** (`HuggingFaceTB`). The **text-only** cousin (llama-style decoder,
   the same family as SmolVLM2's language half). **Simplest port and fastest to converge:**
   reuse `train/llama3` (sdpa + CosSinRoPE swap), point at the SmolLM2 weights +
   tokenizer, and fine-tune on a torchtitan text dataset. No vision code, no `NeuronValidator`
   needed. Great for a quick, high-confidence win.

(If someone wants another multimodal target: a small **Qwen2-VL-2B** is interesting because
0.3.0's *native* multimodal pipeline is already Qwen-shaped — but 2B is the upper end of
comfortable on one device, so treat it as a stretch goal.)
