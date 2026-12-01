<!-- Copyright (c) 2026 Amazon.com and Affiliates. -->
<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Porting task: port Qwen2-VL to Trainium and fine-tune it

This file is the whole porting task: what to build and how to tell each step is done
(Part 1), then the porting guide that gets you there (Part 2).

**Work with claude-code.** This file is written for it. Have Claude read all of it first —
Part 2 holds the three golden rules, the Neuron gap checklist, the torchtitan 0.3.0 API map,
the pitfalls, the Qwen2-VL facts and a "hints from a port that actually happened"
section — then work the milestones in order.

---

# Part 1 — the task

## The task

Get **`Qwen/Qwen2-VL-2B-Instruct`** training on AWS Trainium under **torchtitan 0.3.0**,
then **LoRA fine-tune** it on visual question answering until it beats its own base model.

**This is an adaptation exercise, not a reimplementation one.** You write one out-of-tree
package, `train/qwen2vl/`, from scratch — but it *assembles* Qwen2-VL from parts torchtitan
already has, closes the gaps Neuron has, and loads the real pretrained checkpoint. Almost
nothing here is maths you have to derive.

**Three things are given so you don't lose time on what isn't the lesson:**
- `train/porting_qwen/reference/qwen2_vl/` — HuggingFace's implementation, the architecture
  reference (read it, never import it).
- `train/porting_qwen/reference/torchtitan_contract_snippets.md` — generic torchtitan glue
  (ModelSpec fields, the `GQAttention.Config`/`Module` shapes, the parity-harness template),
  so you don't read torchtitan source for Config shapes. No model logic.
- `train/porting_qwen/reference/qwen2vl_hard_parts.md` — the **two genuinely hard, silent-
  when-wrong kernels handed to you**: the contiguous-chunk M-RoPE cache and the host 3-D
  `get_rope_index` positions. Everything else — the vision tower, the state-dict adapter, the
  decoder, the Neuron-gap wiring, the dataloader — you build yourself.

Three different kinds of knowledge are already on disk, and keeping them apart is most of
the job:

| | holds | your relationship to it |
|---|---|---|
| `train/porting_qwen/reference/qwen2_vl/` | the **architecture** — what Qwen2-VL *is*: dims, geometry, parameter names | consult it; never import it, never transcribe it |
| `torchtitan/models/qwen3_5/` | the **torchtitan idiom** for a VLM — `ModelSpec`, M-RoPE, patch merger, a VLM state-dict adapter | copy the parts that fit — it cannot be imported, and it is a different Qwen |
| `train/` | the **Neuron deltas** — the things stock torchtitan does not do on Trainium | this is the actual exercise |

The middle one is easy to miss and worth the most. Part 2's `qwen3_5` section says exactly
what to copy from it, what to change while copying, and which parts cannot run on Neuron.

---

## Step 0: check the machine first

**Do this before anything else.** The workshop runs inside the workshop container image,
with this repo at `/opt/workshop/code`. The image ships the Python environment
(`/opt/venv`, already on `PATH` — nothing to install) and the **Qwen2-VL-2B-Instruct
weights** in `/opt/workshop/qwen2_vl`, i.e. `../qwen2_vl` from the repo root. The VQA
dataset is not in the image: it lives in `./dataset/vqa`, the same folder the SmolVLM2
workshop trains from.

Verify before you start porting:

```bash
ls ../qwen2_vl/config.json       # weights present
cat dataset/vqa/manifest.json    # dataset present, shows row counts
```

If either is missing, every milestone below fails in a confusing way — the checkpoint
loader reports every key as missing, and the dataloader raises
`No VQA shards under ./dataset/vqa/train`. If the dataset is missing, run `./00_download_dataset.sh`.

---

## What else is prepared for you

Nothing below needs building — it is in the repo.

| | what it is |
|---|---|
| `torchtitan/models/qwen3_5/` | **A vision-language Qwen already in torchtitan**, shipped with 0.3.0 — vision RoPE cache, patch merger, a Qwen-VL state-dict adapter. Not importable (it needs `fla`), so you copy from it. **Part 2 lists exactly what to take.** |
| `train/porting_qwen/reference/qwen2_vl/` | HuggingFace's Qwen2-VL — the **architecture reference**. Use it for dims, geometry and parameter names, and to understand what a piece is *for*. Described below; the reuse / adapt / write split is milestone 1. |
| `train/porting_qwen/reference/torchtitan_contract_snippets.md` | **Generic torchtitan boilerplate snippets** (ModelSpec/GQA Config/`Module` scaffold/trainer+parallelize skeletons/parity harness) with placeholders. Copy-adapt the *glue* so you don't read torchtitan source for its Config shapes — it holds **none** of the model's own logic. |
| `train/porting_qwen/reference/qwen2vl_hard_parts.md` | The **two hardest, silent-when-wrong kernels given to you**: the contiguous-chunk M-RoPE cache and the host 3-D `get_rope_index` positions. Everything else in the model you write yourself. |
| `train/smolvlm2/` | A **finished Neuron VLM port** against this exact setup. Take the *Neuron wiring* from it — config_registry shape, parallelize, the shims, and the index-free vision scatter — rather than its architecture, which is a different model. |
| `train/llama3/` | A finished *text* port, for how to reuse a torchtitan model and just swap attention/RoPE. |
| `train/{checkpoint,validate,compile_support,metrics}.py` | The Neuron-specific shims you will wire into your config: `NeuronCheckpointManager`, `NeuronValidator`, the RMSNorm decomposition. Reuse, do not rewrite. |
| `train/run_neuron.sh` | The launcher. Sets `PYTHONPATH`, the Neuron env and the compiler flags. Always go through it. **The venv must already be active** — it `exec`s `torchrun` off `PATH`, so a shell that hasn't `source`d the venv fails instantly with `torchrun: not found`. |
| `01_train.sh` | The SmolVLM2 training invocation — the shape of the command line you will end up writing for Qwen. |

Run everything **from the repo root**, so `./dataset/*`, `../qwen2_vl` and the
launcher's `PYTHONPATH` resolve. Scratch scripts need `PYTHONPATH=.` on top (see the CPU
checks in Part 2). Point `hf_assets_path` in your `config_registry.py` at
`../qwen2_vl`.

### The architecture reference: `train/porting_qwen/reference/qwen2_vl/`

These three files are the **unmodified HuggingFace `transformers` implementation** of
Qwen2-VL, copied from `transformers` 5.16.1 so you can read the architecture without
digging through site-packages. Licensed Apache-2.0 (Qwen Team / HuggingFace Inc.); the
original headers are intact.

**This is a reference, not a transcription target.** Use it for dims, geometry and what each
piece is *for*. Most of the code you need already exists in torchtitan.

| file | what it tells you |
|---|---|
| `configuration_qwen2_vl.py` | every hyperparameter, and which are vision vs text |
| `modeling_qwen2_vl.py` | the layers. Read the vision tower (`Qwen2VisionTransformerPretrainedModel` and its blocks/patch-embed/merger) and the text model; skip the `…ForConditionalGeneration` generation plumbing |
| `processing_qwen2_vl.py` | how images and text become one token sequence |

1. **Read it, never import it.** Nothing in your package (`train/qwen2vl/`) may
   `import transformers.models.qwen2_vl` — it drags in HF's attention dispatch and dynamic
   shapes, none of which compile on Neuron.
2. **Don't edit these files**, so you can always diff your port against the truth.
3. **Weights are the contract.** The checkpoint has **729** tensors; your model has 730
   keys, because `lm_head.weight` is tied to the embedding. A correct load reports **0
   unexpected and exactly one missing key, `lm_head.weight`**.
4. **The checkpoint's keys are not this file's module paths.** The reference (transformers
   5.x) builds `model.language_model.*` and `model.visual.*`; the safetensors on disk use
   the older layout — `model.embed_tokens`, `model.layers.N.*`, `model.norm`,
   `visual.patch_embed`, `visual.blocks.N.*`, `visual.merger.*`. Map from those.

---

## Milestones, each with a definition of done

Do them in order. Each one is cheap to check and catches a whole class of mistake that is
miserable to debug later. **Do not skip to step 4.**

### 1. The reuse / adapt / write split — ~5 min, no code

Read this file, then adopt the table below rather than deriving your own: it *is* the split.
Qwen2-VL is a **simpler** tower than the 2.5 generation — no windowed attention, a plain GELU
MLP, a LayerNorm merger — so most of it is reuse-and-rename. The index-free **vision-token
scatter** already exists — reuse smolvlm2's `_scatter_vision_embeds` — and the two hard RoPE
kernels are handed to you in `reference/qwen2vl_hard_parts.md`; everything else you write.

| piece in `modeling_qwen2_vl.py` | where it comes from | effort |
|---|---|---|
| text MLP (SwiGLU), `Qwen2RMSNorm` | `make_ffn_config` / `RMSNorm` in `torchtitan.models.common` | reuse |
| `Qwen2VLDecoderLayer`, text model | llama3 `TransformerBlock` + `Decoder` base (`enable_weight_tying=True`) | reuse |
| text attention (GQA) | a **hand-built `GQAttention.Config`** — `make_gqa_config` can't set `bias=True`, and Qwen2 has q/k/v bias | adapt |
| `get_rope_index` (3-D `(t,h,w)` positions) | build on the **host** (`positions.build_mrope_positions`), ship in the batch as `(B, S, 3)` | write |
| `Qwen2VLRotaryEmbedding`, `apply_multimodal_rotary_pos_emb` (M-RoPE) | a `CosSinRoPE` subclass with a **contiguous-chunk** layout — `qwen3_5/rope.py`'s `MRoPE` interleaves, which is wrong for 2-VL | adapt |
| `PatchEmbed` (bias-free Conv3d) | a bias-free `Linear(1176 → 1280)` on the flattened patches | adapt |
| vision RoPE cache, `PatchMerger` | copy the idea from `qwen3_5/vision_encoder.py` (not importable); 2-VL's merger is **LayerNorm + GELU** | adapt |
| vision tower blocks + MLP + attention | **write a small SDPA tower** — qwen3_5's uses FlexAttention (no Neuron backend) and a learned position embedding Qwen2-VL doesn't have | write |
| HF → native key mapping | `smolvlm2/state_dict_adapter.py` as the shape | adapt |
| vision-token scatter, index-free | `SmolVLM2Model._scatter_vision_embeds` in `smolvlm2/model.py` — already index-free, works unchanged | reuse |
| everything from `Qwen2VLForConditionalGeneration` (generation) down | — | skip |

Part 2 has the recipe for each "adapt" and "write" row.

**What is genuinely new for Qwen** (vs the SmolVLM2 template) is small: a short
**full-attention SDPA vision tower** (Qwen2-VL attends over all patches in every block — no
windows), and the **3-D M-RoPE positions**, which must be built on the host and shipped in
the batch (reading image-token offsets on-device would force a host sync and recompile — see
Part 2).

The vision-token scatter (`Qwen2VLModel.forward`, the `masked_scatter` of image embeddings)
looks like work, but it is already solved. HF's data-dependent `masked_scatter` recompiles
every step on Neuron, and `_scatter_vision_embeds` in `train/smolvlm2/model.py` is the
index-free replacement: reuse it, for example by subclassing `SmolVLM2Model` and overriding
only `forward`.

*Done when:* you have the split written down and know where each piece comes from.

### 2. The state-dict adapter maps every key, both directions

Assemble the model — decoder from `llama3`, vision pieces as Part 2 directs, Neuron wiring
from `smolvlm2` — and write `state_dict_adapter.py`.

*Done when:* `to_hf` produces exactly the checkpoint's **729** keys, and
`load_state_dict(..., strict=False)` reports **0 unexpected and exactly one missing,
`lm_head.weight`** — the embeddings are tied, so the model has 730 keys. Check the tie holds.
This is a dict comparison: no device, no compile, seconds per iteration.

### 3. A correct forward pass on CPU — checked against HuggingFace

The strongest possible check, and cheap: build your model on CPU, load the real weights
through your adapter, and compare its outputs **directly to the HF reference** on the same
input. (You may read the HF modules for this scratch check — just don't let your *package*
import them.)

*Done when:*
- the **text-only** logits match HF to within fp32 noise and the **argmaxes are identical**;
- the **vision tower** output matches HF (cosine ≈ 1.0, tiny max abs diff);
- the **full VLM with an image** gives the **same argmax** as HF, which proves your
  host-built 3-D positions match HF's `get_rope_index` and the vision embeddings land in the
  right sequence positions.

Do milestones 2 and 3 in one script so the model loads once. A model that is wired wrong
still returns a tensor of the right shape — parity against HF is what catches a wrong M-RoPE
layout or a missing merger step, both of which barely move a loss. (**A loss-plus-image-
ablation check is not enough here**: the 2B base model's answer-loss is ~4 and zeroing the
image only raises it ~1.17×, so a loss gate can't tell a correct port from a subtly broken
one — use HF argmax parity.) Start from the **parity-harness template in
`reference/torchtitan_contract_snippets.md` §5** rather than writing one from scratch.

### 4. Two steps on the device

**First, the remaining data work — and it is small.** The device milestones need a
Qwen-geometry `dataset.py`, but it is a **thin wrapper**, not new image code. torchtitan's
`MultiModalCollator` (with `patch_order="block"`, `temporal_patch_size=2`) already produces
**bit-for-bit HF `Qwen2VLImageProcessor` patches**, and its `build_mrope_positions` already
reproduces HF `get_rope_index`. So reuse the SmolVLM2 streaming/sample pipeline with Qwen
geometry (`patch_size=14`, `spatial_merge_size=2`, `temporal_patch_size=2`, **OpenAI-CLIP**
normalization, **no tiling**), and add exactly one step: **route the collator's 3-D index
from `mrope_positions` into `positions`** (shape `(B, S, 3)`), which is the contract your
model validated at milestone 3. The stock SmolVLM2 path builds but emits 1-D positions and
single-frame patches, so this wrapper is what makes a device run numerically correct. Your
`config_registry.py` wires everything else (loss, optimizer, `partial_dtensor`, checkpoint,
validator). Verify the wrapper by checking its batch against the same patches/positions your
milestone-3 parity harness feeds the model (pixel_values `(1, 1024, 1176)`, 256 image-pad
tokens, `positions (1, 1024, 3)`, answer-region argmax identical to HF).

Wire `config_registry.py` **with LoRA already on**: rank 128 on `wq`/`wkv`/`wo`, as the
default rather than an opt-in env var. A full-parameter run (AdamW over all 2B+ parameters)
is far heavier and risks exceeding HBM at the first optimizer step, and no CPU check catches
it. LoRA starts with its `B` matrix at zero, so the step-1 loss equals the base model's. For
these 2-step checks, `NeuronCheckpointManager.Config(load_only=True)` skips the final save.
Then run a 2-step debug config:

```bash
# $(date +%s) gives every run its own --dump_folder; never reuse one.
MODULE=train.qwen2vl CONFIG=<your config fn> NGPU=4 \
  ./train/run_neuron.sh --training.steps 2 --metrics.log_freq 1 \
  --dump_folder ./outputs/qwen_dbg_$(date +%s) --compile.enable --compile.backend neuron \
  --compile.components model
```

With smolvlm2's Neuron wiring and the tower sharded per block, this should mostly just work;
if it fails, fix the top traceback frame, rerun, repeat. On a cold NEFF cache the first run
takes a few minutes to reach step 1, including a minute or two of silence after
`Applied FSDP to the model` while the device graphs compile — that is not a hang. The second
run is much faster. `<dump_folder>/structured_logs/*.jsonl` is written live, so check it (or
`ps`) before deciding a run is stuck.

*Done when:* two runs with fresh `--dump_folder`s complete 2 steps and give the **same,
low, reproducible step-1 loss** (random init would be ≈ `ln(151936) ≈ 12`; a loaded model is
far below that). A fresh `--dump_folder` every time — a reused one silently trains from
random init, and a high step-1 loss is the only tell.

### 5. LoRA fine-tune

Your milestone-4 config already trains only the LoRA adapters on the attention projections,
with the vision tower fully frozen; now run it for real (and turn the final checkpoint save
back on). **Use rank 128** — the PE array is 128 wide, so anything below it costs the same
wall clock. Add `--validator.enable` and keep `--validator.freq` a multiple of
`--metrics.log_freq`. Also pass **`--validator.steps 20`**: the config default runs a full
held-out pass (~hundreds of steps) per eval, which dominates a short fine-tune — 20 is plenty
to see the loss move.

Reasonable starting settings (mirroring the SmolVLM2 run): local batch 4, `alpha = rank` (a
scale of 1.0), lr 2e-4 with a short warmup, a few hundred steps. Set the lr in your config
(`--optimizer.lr` is not a valid flag — it lives in `optimizer_kwargs`). For the final save,
keep the model-only DCP checkpoint and do **not** pass `--checkpoint.last_save_in_hf`: the HF
export goes through your adapter's `to_hf`, which has no names for the `lora_*` tensors, so
the fine-tune would not be in it. Add `--checkpoint.export_dtype bfloat16`.

*Done when:* a few hundred steps run clean, the **validation** loss falls steadily (the
train loss is noisy — only a few dozen answer tokens per step), and your trainable-parameter
count is a small fraction of the model (rank 128 on `wq`/`wkv`/`wo`) with **zero** trainable
params in the tower.

### 6. Show it got better

Score the base model and your fine-tune on held-out `val` rows: mean loss over answer
tokens, plus greedy exact match.

How, without writing a generation loop: on CPU, one teacher-forced forward per row. The
answer tokens are the positions whose label is not `-100` (the answer plus `<|im_end|>`).
Answer loss is the mean cross-entropy over them, and greedy exact match holds when the
argmax equals the gold token at **every** one of them. For the fine-tune, build the model and
load the base HF weights as in milestone 3, then load only the adapters from milestone 5's
checkpoint: take the `lora_*` entries of `model.state_dict()` and
`torch.distributed.checkpoint.load(sd, checkpoint_id="<dump_folder>/checkpoint/step-<N>",
no_dist=True)`. One process can do both passes: build the model with LoRA on (its `lora_b`
starts at zero, so it *is* the base model) and score it, wait for
`<dump_folder>/checkpoint/step-<N>/.metadata` (DCP writes it last), then load the `lora_*`
tensors into the same model and score again. Build the scoring dataloader with
`_dataloader(..., infinite=False)` so it stops at the end of the val shards.

*Done when:* the fine-tune's mean answer loss on the held-out rows is clearly below the base
model's. The loss drop is the real signal; at a few dozen rows the exact-match difference is
inside the noise. Most of what the fine-tune buys is answer *format* — the base model says
"in the mirror." where the dataset wants "Mirror."

---

## Rules

0. **Assemble, don't transcribe.** Before writing any component, search torchtitan for it.
   Reuse by import or subclass; copy only when you must change something. A port that
   reimplements what 0.3.0 already ships is a wrong answer even if it trains.
1. **Never edit torchtitan.** It is a pinned pip install. Everything you write lives in
   `train/`. If torchtitan looks like it needs changing, subclass it.
2. **No monkeypatching or runtime shims.** Use the real extension points — `--module`,
   `model_registry()`, `config_registry`, and subclassing components via their nested
   `Config`.
3. **LoRA, not full fine-tuning.**
4. **Read, don't import, `train/porting_qwen/reference/`.** Nothing in `train/qwen2vl/` should
   `import transformers.models.qwen2_vl` — that drags HF's dynamic shapes and attention
   dispatch back in, none of which compiles on Neuron.
5. **Every shape static.** `masked_scatter`, `cu_seqlens` from real image sizes, reading
   image-token offsets to build positions — all free on GPU, all fatal here. Fix the image
   resolution, derive token counts from geometry, and build the 3-D positions on the host.

Part 2 has the detail behind each of these, plus the symptoms you will actually see.

---

## Notes

- `02_test_model.sh` and `03_profile_model.sh` are SmolVLM2-specific. Adapt or ignore.
- The shipped `../neff-cache/` only hits for SmolVLM2's exact canonical config. Your first
  Qwen run will compile from cold — slow, but correct, not a bug.
- After a run exits the NeuronCores stay busy for ~60 s. Relaunch too fast and you get
  `ret=-16`. Wait and retry.
- Judge throughput by `samples/s`, not `tps` — `tps` counts padding.

---

# Part 2 — the porting guide

What claude-code needs while working the milestones: first the rules every Neuron port
follows, then what is specific to Qwen2-VL.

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

   **Before you write a line, list what 0.3.0 already ships: `ls $(python -c "import
   torchtitan,os;print(os.path.dirname(torchtitan.__file__))")/models`.** As of 0.3.0 that
   is `llama3`, `qwen3`, `qwen3_5`, `deepseek_v3`, `flux`, `gpt_oss`, `kimi_k2_7`,
   `muse_glimmer`, `common`. **`qwen3_5` is a vision-language Qwen port** — see the `qwen3_5`
   section below. Grepping it for the thing you are about to write is the
   single highest-return habit in this port.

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
   `train/llama3/config_registry.py`). The vision tower also uses `ScaledDotProductAttention`
   — **but bidirectional**: pass `is_causal=False` at the call site (it is a forward arg, not
   a config field). Trade-off: sdpa attends across packed document boundaries — accepted for
   Neuron.
2. **RoPE = `CosSinRoPE` (real), not `ComplexRoPE`.** neuronx-cc rejects complex dtypes.
   `CosSinRoPE.Config` has identical fields, so copy them across — but set
   `scaling="none"` (CosSinRoPE has no `"llama"` long-context scaling; it raises).
3. **RMSNorm decomposition.** `aten._fused_rms_norm` is "marked illegal" under the Neuron
   compile backend. Import + call `register_neuron_rms_norm_decomposition()` from
   `train/compile_support.py` at the top of your `config_registry.py` (already done
   in the examples). Needed even on torch-neuronx 2.14.
4. **FSDP backend = `partial_dtensor`.** Set `ParallelismConfig(...,
   spmd_backend="partial_dtensor")`. The default `spmd_types`/`full_dtensor` path requires
   params to already be DTensors on the SPMD mesh (`distribute_module`); hand-assembled
   models have plain-tensor params and fail with *"all parameters must be DTensors"*. In
   `parallelize.py`, resolve the mesh with `resolve_fsdp_mesh` only under the DTensor
   backends, else `get_mesh(["fsdp"])` — see `train/smolvlm2/parallelize.py`.
5. **Checkpoint = `NeuronCheckpointManager`.** Loading pretrained weights (and saving) uses
   DCP object-collectives that the Trainium SDMA engine rejects at NGPU=4
   (*"invalid input block size … NRT EXECUTION FAILED"*). `train/checkpoint.py`
   routes DCP's coordination through a gloo group. Wire `checkpoint=NeuronCheckpointManager.Config(...)`.
6. **Validation = `NeuronValidator`** (only if your batch has non-tensor values, i.e. any
   multimodal or `special_tokens` model). 0.3.0's `trainer.py` guards its batch device-move
   with `isinstance(Tensor)` but `Validator.validate` does not, so `v.to()` crashes on a
   `None`/dict. `train/validate.py` mirrors `validate()` with that one guard. Wire
   `validator=NeuronValidator.Config(...)`. Pure text models don't need this.
7. **3-D M-RoPE positions on the host.** *(VLMs with multimodal RoPE — this is the one gap
   SmolVLM2 doesn't have.)* Qwen's `get_rope_index` derives per-token `(t, h, w)` positions
   from where the image tokens land in the sequence. Doing that on-device is a host sync and
   recompiles per batch. Build them on the dataloader workers and ship them in the batch as
   `positions` of shape `(B, S, 3)`; the decoder takes them as a forward kwarg. See
   `positions.build_mrope_positions`.
8. **Env:** `NEURON_LOGICAL_NC_CONFIG=2` (torch-neuronx 2.14 on trn2), the compiler flags,
   and `--compile.components model` (compile the model, **not** the loss). The launcher
   sets all of this.

---

## 0.3.0 API map (names that moved vs older torchtitan / HF assumptions)

| need | 0.3.0 location / form |
|---|---|
| `Embedding`, `Linear` | `torchtitan.models.common` (moved out of `nn_modules`; `GELU`/`LayerNorm`/`RMSNorm` stayed) |
| checkpoint manager | `torchtitan.components.checkpointer` (package: `base`, `dcp`); `components.checkpoint` is only a compatibility re-export of it |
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
- **CPU `model.build()` passing means almost nothing** for the *device* gaps — the `fsdp`
  mesh name, the DTensor/`partial_dtensor` issue, the validation `.to()` crash only appear
  on-device. (A CPU forward checked **against HF**, milestone 3, is a different and very
  strong check — it proves numerics. Do both.)
- **Iterate on the first error only.** Each device run surfaces one gap; read the top
  traceback frame, fix that, rerun. Don't speculatively fix many things at once.
- **Reused `dump_folder` silently trains from random init** (the checkpoint manager skips
  the HF load). The tell is the **step-1 loss**: a correctly-loaded pretrained model has a
  low, reproducible step-1 loss; random init is ≈ `ln(vocab)`. Always use a fresh dump folder.
- **Judge speed by `samples/s`, not `tps`.** `tps` counts padding; sequence-length changes
  move it opposite to real throughput.
- **The 60-second core hold.** After a run exits, the NeuronCores stay busy ~60 s; relaunch
  too fast and you get `ret=-16`. Wait, then retry.
- **Compile the model only** (`--compile.components model`). Compiling the loss adds a
  Neuron-specific wrinkle you don't need.
- **Keep `--validator.freq` a multiple of `--metrics.log_freq`** (validation resets the
  throughput counters).
- **Warm NEFF cache is config-specific.** The shipped `../neff-cache/` hits only for the exact
  canonical SmolVLM2 config. Your Qwen run compiles from cold — correct, just slower.

---

## `torchtitan.models.qwen3_5` — useful, but you cannot import it

0.3.0 ships a vision-language Qwen at `torchtitan/models/qwen3_5/`. It is worth reading, but
**it cannot be imported**: its package `__init__` pulls in `.model`, which imports
`fla.modules…` (flash-linear-attention, for Qwen3.5's GatedDeltaNet), and no published
`flash-linear-attention` provides `fla.modules`. Python executes a package's `__init__`
before any submodule, so even `from torchtitan.models.qwen3_5.rope import MRoPE` fails.
**Copy what you need into your package**, with a provenance comment. Do not install `fla`,
and do not hack `sys.modules` (golden rule 2).

**Worth copying (≈150 lines total):** from `vision_encoder.py`, `_compute_2d_rope_cache`,
`VisionRotaryEmbedding` and the `PatchMerger` *shape* — 2-VL's merger is **LayerNorm + GELU**
(HF keys `visual.merger.ln_q` = LayerNorm, `visual.merger.mlp.0` = `fc1`, `visual.merger.mlp.2`
= `fc2`). 2-VL's tower MLP is a **plain `fc1 → quick_gelu → fc2`** (mlp_ratio 4), which
matches qwen3_5's `VisionMLP` shape — so that one you can reuse closely. **Do not** copy
qwen3_5's attention: it is FlexAttention (Neuron gap 1) and carries a learned position
embedding Qwen2-VL doesn't have. Write a small bidirectional `ScaledDotProductAttention`
block instead.

**M-RoPE: copy the idea, not the layout.** `qwen3_5/rope.py`'s `MRoPE(CosSinRoPE)` assigns
the T/H/W frequency sections **interleaved with stride 3** (Qwen3-VL style). Qwen2-VL uses
**contiguous chunks** (same as 2.5): with `mrope_section = (16, 24, 24)`, columns 0–15 take
the T position, 16–39 H, 40–63 W. Using the stock class with `(16, 24, 24)` indexes past the
cache and raises; with other values it runs and is silently wrong. **Subclass `CosSinRoPE`
with a chunked layout** — this is the single most error-prone piece; get it right by
construction (the layout detail is in the facts section).

**Reuse as-is (this one is importable):** `MultiModalCollator(build_mrope_positions=True)` in
`torchtitan/hf_datasets/multimodal/mm_collator.py` cooperates with host-built 3-D positions.
Needs `"block"` packing.

**Read for structure:** `qwen3_5/state_dict_adapter.py` (a Qwen-VL HF key mapping; the keys
are Qwen3.5's, not 2-VL's) and `parallelize.py` (already branches on `spmd_backend`).

**Do not follow:** anything using `flex_attention.BlockMask`, `varlen`, `GatedDeltaNet` or
`_causal_conv1d_varlen` — gap-checklist item 1 rules those out on Neuron. The decoder comes
from `llama3`/`qwen3`, not from `qwen3_5`.

**Two silent-wrong traps in this area:**

- `ScaledDotProductAttention` defaults to `is_causal=True`. A vision tower is bidirectional;
  pass `is_causal=False` explicitly, or the tower runs causal with no error. It is a
  **forward** argument — `self.inner_attention(q, k, v, is_causal=False)` — not a config field;
  `ScaledDotProductAttention.Config(is_causal=False)` raises.
- `LoRAConverter` matches on the **last FQN segment**. If a tower linear shares a name with a
  decoder LoRA target (`wq`, `wkv`, `w1`, …) it gets adapted too, and "zero trainable params
  in the tower" quietly fails. Give tower layers disjoint names (e.g. `qkv`, `proj`).

---

## Qwen2-VL on torchtitan 0.3.0 — facts you would otherwise dig for

**Read exactly these — skim, don't study — and nothing else until you hit a question:**

| file | what you need from it |
|---|---|
| `train/smolvlm2/__init__.py` | the `model_registry() → ModelSpec` pattern and `_inner_attention` (sdpa) |
| `train/smolvlm2/model.py` | how a VLM `forward` wires tower → projector → decoder, and `_scatter_vision_embeds` |
| `train/smolvlm2/state_dict_adapter.py` | the adapter shape: `from_hf` / `to_hf` with a regex layer map |
| `train/smolvlm2/config_registry.py` | the `_dataloader()` shape — the rest is measurement commentary |
| `train/smolvlm2/prompt.py` | the formatter you replace (contract below) |
| `torchtitan/models/common/rope.py` | `CosSinRoPE`: cache layout `(S, [cos \| sin])`, the method you override |
| `torchtitan/models/qwen3_5/vision_encoder.py` | `_compute_2d_rope_cache`, `VisionRotaryEmbedding`, the merger/MLP shapes — copy the idea |
| `train/porting_qwen/reference/qwen2_vl/modeling_qwen2_vl.py` | the vision tower and text model you are porting; skip the generation plumbing |

**Geometry — use exactly this.** Fixed **448×448** images (resize, OpenAI-CLIP mean/std) →
32×32 patches of 14 px → 2×2 merge → **256 vision tokens**, which fit in `seq_len=1024`. No
tiling (`image_split_grid=1`), no windowing. The CLIP normalization is
mean `(0.48145466, 0.4578275, 0.40821073)`, std `(0.26862954, 0.26130258, 0.27577711)` — not
SmolVLM's `(0.5, 0.5, 0.5)`.

**Data — reuse `train/smolvlm2/dataset.py`'s `MMDataLoader` for the plumbing**, configured
with `patch_size=14, temporal_patch_size=2, spatial_merge_size=2, fixed_image_size=448,
image_split_grid=1, build_mrope_positions=True` and the CLIP mean/std. With `patch_order=
"block"` and `temporal_patch_size=2` the collator already emits **HF-correct Qwen patches**
and the **3-D M-RoPE positions** (== HF `get_rope_index`), so the only new data code is a
thin wrapper that **routes the collator's `mrope_positions` into `positions`** (the stock
SmolVLM2 path leaves `positions` 1-D), plus a Qwen chat `prompt_formatter`. The full template, **including the default system turn**:
`<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|vision_start|>`
+ 256 × `<|image_pad|>` + `<|vision_end|>{question}<|im_end|>\n<|im_start|>assistant\n`; the
completion is the answer, and `add_eos` appends `<|im_end|>` (it is the tokenizer's EOS).
Special tokens: image `<|image_pad|>`, `<|vision_start|>` / `<|vision_end|>`, pad
`<|endoftext|>`. Formatter contract (same as smolvlm2's):
`fmt(texts, *, num_vision_tokens, tile_grid, tokenizer) -> (prompt, completion)`; `texts` has
`None` at each image slot and **the last non-`None` entry is the answer**. The 3-D positions
arrive in the batch (shape `(B, S, 3)`); hand them to the decoder layers in place of the 1-D
`positions`.

**Decoder.** llama3/qwen3 `TransformerBlock` on a `Decoder` base with
`enable_weight_tying=True`. Qwen2 has q/k/v **bias**, and `make_gqa_config` has no bias
argument, so **build the `GQAttention.Config` by hand**. The attention config holds a
`QKVLinear` config whose **`wk`/`wv` are built from one `wkv` entry**, so the biased
projections map to `qkv_linear.wq`/`wk`/`wv` (set `bias=True` on each) and `o_proj`/`wo` is
bias-free. **Set `head_dim=128` explicitly** — `GQAttention` only applies its `head_dim**-0.5`
scaling when `head_dim` is given, so relying on the `dim // n_heads` default leaves the
attention unscaled and silently wrong. Text dims: dim 1536, 28 layers, 12 heads / 2 KV,
head_dim 128, hidden 8960, rope_theta 1e6, `mrope_section=(16, 24, 24)`, vocab 151936, norm
eps 1e-6.

**Checkpoint keys use the *old* layout, not the reference file's module paths.** The
reference (transformers 5.x) builds `model.language_model.*` and `model.visual.*`, but the
safetensors on disk are keyed `model.embed_tokens.weight`, `model.layers.N.…`,
`model.norm.weight`, `lm_head` absent (tied), and `visual.patch_embed.proj.weight`,
`visual.blocks.N.…`, `visual.merger.…`. Map from these — or print the first keys of
`model.safetensors.index.json` to see them. There are **729** tensors.

**Norm eps is 1e-6 everywhere, and torchtitan's `RMSNorm.Config` defaults to 1e-5** — set it
on every norm, text and vision. Forgetting is silent.

**Tower constants not in `config.json`:** vision RoPE theta **10000** (the 1e6 in
`config.json` is the *text* RoPE); rotary dim = head_dim // 2 = **40**; flattened patch dim
**1176** = 3 × 2 × 14 × 14.

**Tower layer layout (32 blocks, dim 1280, 16 heads × 80):** attention is **one fused `qkv`
Linear** 1280→3840 with bias, laid out `(seq, 3, heads, head_dim)` — keep it fused,
`qkv(x).view(B, S, 3, 16, 80).unbind(2)`, and `proj` 1280→1280 with bias; the adapter stays a
pure rename. MLP is plain `fc1 → quick_gelu → fc2` (hidden `1280×4 = 5120`), both with bias.
Block norms `norm1`/`norm2` are **LayerNorm** (eps 1e-6) — they have a `.bias` in the
checkpoint (`visual.blocks.N.norm1.bias`), so RMSNorm would silently drop it and break vision
parity. **Every block runs full bidirectional
attention over all patches — there is no windowed attention.** The merger is LayerNorm + a
two-Linear GELU MLP to the text dim (1536).

**Plumbing you would otherwise read source for:**
- Module configs: **omit `param_init` entirely** — for a checkpoint-loaded port the weights
  come from the adapter, and `Linear`/`RMSNorm` without a `param_init` fall back to
  `reset_parameters()`, which is fine. Note the `make_ffn_config`/`make_gqa_config` helpers
  *require* `param_init`, so to skip it you **hand-build the configs directly**
  (`FeedForward.Config` for the SwiGLU MLP, `GQAttention.Config` for attention) rather than
  calling those helpers. (Only if you *do* set a `param_init` on a `bias=True`
  Linear must you also include a `"bias"` entry.)
- `GQAttention.forward` passes `positions` unchanged to `rope._reshape_cache(query,
  positions)`. So hand the 3-D `mrope_positions` to the decoder layers *as* `positions` and
  override `_reshape_cache` for the `positions.ndim == 3` case — that is all M-RoPE needs.
- Geometry buffers (vision RoPE cache, masks) must be rebuilt after `to_empty()`: do it in
  `_init_self_buffers(self, *, buffer_device=None)`, declared the way torchtitan's own
  modules do (`models/common/rope.py`). smolvlm2's `SigLIPVisionEncoder` shows the pattern.
- `vision_to_patches` emits each patch flattened as `(c, pt, ph, pw)`, which equals
  `Conv3d.weight.flatten(1)` — so HF's `patch_embed.proj` Conv3d becomes a bias-free `Linear`
  with `weight = conv.weight.flatten(1)`.
- **Activations must not be bare `nn.Module` children.** torchtitan's
  `verify_module_protocol()` walks submodules and rejects any child that lacks its protocol —
  a plain `nn.GELU()`/`QuickGELU()` assigned as a submodule fails there. Apply the activation
  **functionally in `forward`** (`F.gelu(x)`, or `x * sigmoid(1.702 * x)` for quick-GELU);
  it is parameter-free, so the numerics are identical.
- The Qwen tokenizer has no BOS (`add_bos` is a no-op); the end-of-turn token is `<|im_end|>`.
- A subclass of a torchtitan module needs its own nested `class Config(Parent.Config): pass`:
  `Config.build()` constructs the class that owns the `Config`, so without it you build the
  parent.
- Do not add `lm_head.weight` back in `from_hf` the way torchtitan's `qwen3` adapter does. The
  tie plus `load_state_dict(strict=False)` covers it, and DCP loads fine on the device.

**Torchtitan contract checklist — the part that otherwise sends you into the source.** These
are field names and base classes, not logic; getting them from here saves the reading both
reference ports do. **Copy-adaptable snippets for every item below are in
`reference/torchtitan_contract_snippets.md`** (generic glue, placeholders, no model logic):
- A hand-written module (the vision tower and its sub-blocks) must subclass
  **`torchtitan.protocols.module.Module`** (not bare `nn.Module`) with a nested
  `class Config(Module.Config)`, and hold its child layers in torchtitan's **`ModuleList`**
  (same import) — **not** `nn.ModuleList`; `verify_module_protocol` walks it and rejects a
  plain one.
- The `ModelSpec` your `model_registry()` returns has required fields — copy the shape from
  `train/smolvlm2/__init__.py`: `parallelize_fn=`, `pipelining_fn=pipeline_llm` (from
  `torchtitan.distributed.pipeline_parallel`), `state_dict_adapter=<yours>`,
  `post_optimizer_build_fn=None`.
- The model's own `Config` must implement `get_nparams_and_flops` — reuse smolvlm2's shape
  (subtract the vision params so reported MFU is a decoder-only lower bound).

**M-RoPE layout is chunked:** with `mrope_section=(16, 24, 24)`, frequency columns 0–15 take
the T position, 16–39 H, 40–63 W. `CosSinRoPE`'s cache is `cat([cos(θ), sin(θ)])` with
`θ = cat([freqs, freqs])` (rotate-half), so cos and sin are each 128 wide and the 64-column
pattern repeats **inside each of them**: columns 64–127 of cos are T/H/W again, and the same
for sin. Split cos and sin separately with the sections listed twice,
`list(mrope_section) * 2`. Getting this wrong is silent.

**Vision-token scatter: reuse, don't write.** `SmolVLM2Model._scatter_vision_embeds`
(`train/smolvlm2/model.py`) is already index-free — a cumsum, a fixed-shape
`index_select` and `torch.where` — and works unchanged for Qwen: for example, subclass
`SmolVLM2Model` and override only `forward`, passing
`image_mask = tokens == special_tokens["image_id"]` (`MultiModalTokenizer` exposes `image_id`
from the special tokens — no need to hunt for the literal id).

**LoRA.** `LoRAConverter` only walks `Linear.Config`, so freeze the vision tower and
`tok_embeddings` explicitly (the tower's LayerNorms would otherwise stay trainable and force
dgrad through the whole tower; the embedding is tied to `lm_head`). Keep tower linear names
disjoint from the decoder targets (`qkv`, `proj` are fine while targets are `wq/wkv/wo`).

**CPU checks (milestones 2–3), the fast way.** One scratch script, run on the device host's
CPU. Build on meta → `to_empty(device="cpu")` → `init_weights(buffer_device="cpu")`; load the
safetensors shards from `../qwen2_vl/` through your adapter's `from_hf` and
`load_state_dict(strict=False)` (expect exactly `lm_head.weight` missing). Then compare your
forward **against the HF reference** on the same input — text logits (bit-exact argmax),
vision tower (cosine ≈ 1), and the full VLM with an image (same argmax). No backward needed.
Don't name a scratch script after a stdlib module (`inspect.py`, `types.py`) — it breaks
`import torch`. Run it from the repo root as `PYTHONPATH=. python scratch/m23.py`.

Two small traps: restrict the adapter's layer-index regex to `(layers|blocks)\.(\d+)\.` —
a generic `\.(\d+)\.` also matches `visual.merger.mlp.0/2` — and **substitute with a
backreference, `\1.{}.`, not a literal `"layers.{}."`**: Qwen2-VL has *both*
`model.layers.N` (decoder) and `visual.blocks.N` (vision), so a literal replacement rewrites
`blocks`→`layers` and silently breaks the vision key map (smolvlm2's template can use a
literal because it has only one stack). And `ModelSpec` needs a `parallelize_fn` even for CPU
checks; weight tying is `enable_weight_tying=True` on the `Decoder.Config`.

---

## Hints from a port that actually happened

A Qwen2-VL-2B port was built and **verified numerically against HuggingFace on CPU**
(milestones 1–3) against this exact setup. These are the things that cost real time, in the
order they bit. None are guessable from the docs, and most are not Neuron's fault — they are
**unwritten naming contracts** inside torchtitan and the HF checkpoint. Items marked
*(device)* are inherited from the SmolVLM2/Neuron experience and are what to expect at the
device milestone, not things re-measured on 2-VL here.

1. **Name a block stack `layers`. Not `blocks`, not `encoder_layers`.**
   `ActivationCheckpointing.apply` calls `model.get_submodule("layers")` and `apply_compile`
   iterates `model.layers.named_children()` — literal string lookups. Any other name throws
   under AC and silently *skips* per-block compile (looks fine, just slower). This applies to
   the vision tower too, even though HF calls it `visual.blocks.N`. Absorb the rename in the
   state-dict adapter, not the model.

2. **Make the state-dict adapter map 100% of keys in both directions, before anything
   else.** Cheapest high-value check in the port: a dict comparison, no device. The
   checkpoint has **729** tensors; the model has **730** keys because `tie_word_embeddings:
   true` makes `lm_head.weight` the same tensor as `tok_embeddings.weight`. Correct result:
   `to_hf` produces exactly the 729, and `load_state_dict(..., strict=False)` reports **0
   unexpected and exactly one missing, `lm_head.weight`** — then assert the tie actually holds.
   `load_state_dict(..., assign=True)` silently breaks the tie. Watch the biased q/k/v
   (`.weight` **and** `.bias`; `o_proj` is bias-free), the Conv3d patch kernel flattened to a
   Linear, and the merger's `mlp.0`/`mlp.2` → `fc1`/`fc2`.

3. **Prove correctness on CPU against HF, not just "a forward ran".** A model wired wrong
   still returns the right shape. Compare logits to the HF reference: text argmax should be
   identical, the vision tower cosine ≈ 1, and the full VLM's argmax identical — that last one
   is what proves the 3-D positions and the vision scatter are right. A wrong M-RoPE layout or
   a missing merger step barely moves a *loss* but changes the argmax, so parity catches them.

4. **The M-RoPE layout is the top trap, and it is silent.** Qwen2-VL uses **contiguous**
   T/H/W chunks, not qwen3_5's interleaved stride-3. Subclass `CosSinRoPE` and split cos/sin
   with `list(mrope_section) * 2`. Get it right by construction — the HF-parity check in
   milestone 3 is what tells you you did.

5. **Build the 3-D positions on the host.** `get_rope_index` reads where image tokens land —
   data-dependent, so on-device it is a host sync and a per-batch recompile. Compute `(t,h,w)`
   per token on the dataloader workers and ship `(B, S, 3)` in the batch. This is the one
   Neuron gap SmolVLM2 doesn't have.

6. **Every shape must be static.** *(device)* HF code is full of data-dependent work that is
   free on GPU and fatal on Neuron: `masked_scatter`, `cu_seqlens` from real image sizes,
   building positions from token offsets. Fix the image resolution, derive token counts from
   geometry, express permutations as reshapes, and build positions on the host.

7. **The collator's contract, exactly.** `MultiModalCollator.__call__` returns
   `(input_dict, labels)`; the token key is **`input`** and it is passed *positionally* to
   `forward`, so your signature's first argument must be the token ids. Labels come back
   **already shifted**, so logits index *i* predicts `labels[i]` — do not shift again.

8. **Buffers derived from geometry must be `persistent=False`.** Otherwise they land in your
   state dict, and every checkpoint load reports unexpected keys and you go hunting for a bug
   that isn't there.

9. **Build on meta, then fill.** `with torch.device("meta"): model = spec.model.build()`,
   then `model.to_empty(device=...)`, then `model.init_weights(buffer_device=...)`. Building
   a 2B model directly on CPU wastes minutes per edit-run iteration.

10. **Shard a big vision tower per block, not as one FSDP unit.** *(device)* The reference
    `apply_fsdp_to_vision_encoder` shards whatever you hand it as a single unit. A large tower
    then dies in the Neuron runtime building DMA descriptors, surfacing at step 1 as an
    `allgather` execution error. Loop the helper over each block first, then call it on the
    encoder.

11. **If you took smolvlm2's Neuron wiring, shard the tower per block and run with LoRA on,
    the first device run should mostly just work.** *(device)* Failures come one at a time,
    roughly: mesh name → DTensor backend → checkpoint collectives → validation `.to()` → FSDP
    of the tower. Fix the top traceback frame, rerun, repeat — don't batch fixes.
