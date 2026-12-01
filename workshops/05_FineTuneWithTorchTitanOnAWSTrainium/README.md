<!-- Copyright (c) 2026 Amazon.com and Affiliates. -->
<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Fine-tune SmolVLM2 on AWS Trainium

Fine-tune a small vision-language model (SmolVLM2-256M) on visual question answering,
on an AWS Trainium (`trn2`) instance, using public **torchtitan 0.3.0** plus the
`train/` package (all the Neuron-specific bits). Then test your model in a
browser UI.

Run everything from this directory (the repo root). The container image ships the Python
environment (`/opt/venv`, already on `PATH`) and the model weights, so there is nothing to
install. The VQA training data is **not** in the image: download it into `./dataset/vqa`
first (step 0).

---

## 0. Download the dataset

```bash
./00_download_dataset.sh
```

This downloads the TallyQA, COCO-QA and VSR subsets of
[HuggingFaceM4/the_cauldron](https://huggingface.co/datasets/HuggingFaceM4/the_cauldron)
(see [`NOTICE`](NOTICE) for their licenses) and prepares them as parquet shards with one
question/answer per image:

```
dataset/vqa/
  manifest.json            row counts (train_rows, val_rows, per-subset)
  train/shard-*.parquet    columns: image, question, answer, source
  val/shard-*.parquet      1984-row held-out split used for validation loss
```

The output is deterministic (fixed seed), so every participant trains on identical data.
Rerunning is a no-op once `manifest.json` exists; pass `--force` to rebuild. Run
`./00_download_dataset.sh --help` for options (subsets, holdout size, shard size, output dir).

---

## 1. Launch the training job

```bash
./01_train.sh
```

This fine-tunes SmolVLM2-256M for 450 steps on 4 NeuronCores and writes everything to a
fixed output dir, **`./outputs/smolvlm2`**, recreated fresh each run. The first launch
compiles for a few minutes; reruns reuse the shipped NEFF cache (`../neff-cache`, built into the container) and start
fast.

Metrics (loss, grad_norm, throughput, and validation loss) are logged locally and
offline to a Trackio database — nothing is uploaded. View them with:

```bash
trackio show --project smolvlm2-neuron
```

Edit `01_train.sh` to change steps, batch size, etc.

---

## 2. Test the model you just trained

```bash
./02_test_model.sh
```

This launches a browser UI. Ask the sample images questions and compare four answers
side by side:

- **Ground truth** — the dataset's answer
- **Base model** — pretrained SmolVLM2 (before any fine-tuning)
- **Reference model** — our best model (`../reference_model`, a 64-rank run), built into the container
- **Your model** — what you just trained (`./outputs/smolvlm2`)

Open the printed URL. (The reference model lets you see how close your run got to the best
result we obtained.)

---

## 3. Profile your model

```bash
./03_profile_model.sh                        # profile + summary + UI  (default)
./03_profile_model.sh --mode profile-only    # just write the artifacts
./03_profile_model.sh --mode summary-text    # + headless text summary
./03_profile_model.sh --mode visualize       # + launch the neuron-explorer UI
```

Options: `--mode`, `--batch <N>` (per-core batch to profile, default 4), `--name <str>`
(UI profile name), `--explorer <path>`. Run `./03_profile_model.sh --help` for details.

Runs a few training steps with the on-device profiler on (capturing one core for one
step), then opens the capture in `neuron-explorer` — per-op FLOPs, DMA bytes, and engine
busy time, i.e. where your MFU goes. The profiled step is ~300× slower than normal (that's
expected); read the device `total_time`, not host timings. Artifacts land in
`./outputs/profile/profiling/neuron/` (`summary.txt` for the headless summary).

### Reading the device profile — what the blocks are

The capture is **one full training step** (forward + backward + optimizer) of SmolVLM2 on
**one core** at the profile batch (default 4). Here is the full model stack the profiler
walks — forward runs top-to-bottom, backward replays it bottom-to-top:

```
   pixel_values (image 512×512)                         tokens (text ids)
            │                                                   │
 ┌──────────▼─────────────────────────────────────┐            │
 │ SigLIP vision tower        LayerNorm · GELU-tanh │            │
 │  patch embed  32×32 = 1024 patches → dim 768     │            │
 │  ┌───────────────────────────────────────────┐  │            │
 │  │ × 12 encoder layers                         │  │            │
 │  │   LayerNorm → self-attn (bidirectional)     │  │            │
 │  │   LayerNorm → MLP  fc1→GELU→fc2  (3072)     │  │            │
 │  └───────────────────────────────────────────┘  │            │
 │  post_layernorm                                  │            │
 │  pixel-shuffle ×4  → 64 tokens × (768·16=12288)  │            │
 │  modality projection  Linear 12288 → 576         │            │
 └──────────┬───────────────────────────────────────┘           │
            │ vision_embeds (64 × 576)                            │
            │                                    tok_embeddings (49280 → 576)
            ▼                                                     ▼
      scatter vision_embeds into the <image> placeholder positions
            │
 ┌──────────▼─────────────────────────────────────┐
 │ Text decoder (llama3-style)   RMSNorm · SwiGLU  │
 │  ┌───────────────────────────────────────────┐  │
 │  │ × 30 layers                                 │  │
 │  │   RMSNorm → GQA attn 9/3 + RoPE  (head 64)  │  │
 │  │   RMSNorm → SwiGLU  (hidden 1536, SiLU)     │  │
 │  └───────────────────────────────────────────┘  │
 │  final RMSNorm                                   │
 └──────────┬───────────────────────────────────────┘
            ▼
      lm_head  Linear 576 → 49280   →   logits
            ▼
      cross-entropy loss            (eager — not compiled, so no NEFF)
```

On the `TensorMatrix` (matmul) engine you'll see a sequence of execution blocks. Identify
them by the **norm type**, which is the decisive fingerprint:

- **LayerNorm** (+ biases, tanh-GELU, *bidirectional* attention, no RoPE) → the **SigLIP
  vision tower** only (`train/smolvlm2/vision_encoder.py`).
- **RMSNorm** (+ RoPE — the sin/cos multiplies and transposes — + SwiGLU, + *causal GQA*
  attention) → the **text decoder / language model** only (30 layers, dim 576, GQA 9/3).

The step runs in module order (`model.py:forward`) and the backward replays it in reverse:

| # | block | fingerprint |
|---|-------|-------------|
| 1 | **SigLIP vision forward** (incl. pixel-shuffle connector + projection to 576) | LayerNorm, tanh-GELU, bias, bidirectional attn |
| 2 | **Text-decoder forward** (30 layers) + final RMSNorm | RMSNorm, RoPE transposes, SwiGLU, causal GQA |
| 3 | **LM-head forward** | one wide matmul into vocab (49280) |
| 4 | **LM-head backward** | wide matmul again, transposed operands |
| 5 | **Text-decoder backward** (30 layers) | same ops as (2), ~2× the matmuls |
| 6 | **Connector / scatter + embeddings backward** | index_select/where grads, projection dW (little matmul) |
| 7 | **SigLIP vision backward** | LayerNorm again, transposed matmuls |

#### Measured timings (reference capture)

The blocks above are the *identification*; here is how long each actually took in one reference
capture (batch 4, one core, 479.8 ms total), read from the `Instruction` table's `Tensor`-engine
rows (block boundaries = matmul engine idle for >1 ms):

| phase | start → end (ms) | dur | % step |
|---|---|---|---|
| startup (input staging / first-graph setup) | 0 → 102 | ~102 | 21% |
| **SigLIP vision forward** | 102.0 → 122.6 | 20.6 | 4.3% |
| **Text-decoder forward** (30 layers) | 128.7 → 203.9 | 75.2 | 15.7% |
| **LM-head + cross-entropy** (fwd + its bwd) | 210.2 → 246.6 | 36.4 | 7.6% |
| **Text-decoder backward** (30 layers) | 252.3 → 345.5 | 93.2 | 19.4% |
| **← idle gap →** | 347.3 → 369.2 | **21.9** | 4.6% |
| **SigLIP vision backward** | 369.2 → 404.8 | 35.6 | 7.4% |
| idle gap | 406.0 → 424.4 | 18.4 | 3.8% |
| **optimizer / embeddings** | 424.4 → 435.4 | 11.0 | 2.3% |
| idle gap → output writeback | 435.4 → 448.0 | 12.6 | 2.6% |

Backward/forward ratios fall out directly: decoder **93/75 = 1.24**, SigLIP **36/21 = 1.73**
(backward heavier, as expected). Your own capture will differ in absolute ms but should show the
same shape.

Two things that trip people up:

- **Forward vs backward** look alike by op *name* (both regions show RMSNorm, matmul, …).
  Tell them apart by **direction and count**: backward emits ~2 matmuls per forward matmul
  (`dX = dY·Wᵀ` and `dW = Xᵀ·dY`, each fed by a `transpose`), so backward blocks are visibly
  longer (here 1.24× and 1.73× their forward time, about 27% of the step in total), and
  they appear in **reverse module order**.
- **The loss is eager**, not a NEFF (we compile `--compile.components model`, not the loss).
  It sits between blocks 3 and 4 as scattered small ops / a gap — don't hunt for a "loss block".
- **Gaps on the matmul engine are normal, and not all of them are the same.** A gap is any
  window where `TensorMatrix` is idle. Some are *work* on other engines (a `Vector`/`GpSimd`
  op like the scatter/gather backward, or a DMA transfer); others are pure **synchronization
  bubbles** — the runtime draining and semaphore-signalling across engines at a graph / sub-model
  boundary, with nothing actually running. Don't assume which: open the `Instruction` table for
  that window and read the per-engine opcode mix. All `DRAIN`/`NOTIFY`/`EVENT_SEMAPHORE` = a sync
  stall; `MATMUL`/DMA/`Vector` ops = real work. (In our reference capture the big ~22 ms gap is a
  sync stall — see the worked example below.)

#### Worked example — what the ~22 ms gap actually is

In the measured table above, the largest idle gap is the **21.9 ms** between the text-decoder
backward and the SigLIP backward. It is worth dissecting because the intuitive guess (DMA /
scatter-gather work) is wrong here.

**The ~22 ms gap between the decoder backward and the SigLIP backward is a synchronization
stall, not DMA or compute.** Extracting every instruction inside that window shows: **zero**
`Tensor`/`Vector`/`Scalar` instructions, ~146 `GpSimd` instructions totalling only 0.03 ms of
busy time, **zero** DMA packets on the captured queues, and the opcodes are all
`DRAIN`/`NOTIFY`/`EVENT_SEMAPHORE`/`NOP`. So at the sub-model seam (LLM decoder ↔ SigLIP) the
runtime drains and semaphore-signals across engines and simply **stalls** ~22 ms before it
launches the vision-backward graph — an engine-sync / host-dispatch bubble, not activation
restore and not bandwidth. The same pattern repeats at 406→424 ms before the optimizer. (A
caveat: the exported instruction table is sparse, so DMA on an un-exported queue can't be
*absolutely* ruled out — but the spill/reload queue is idle here too.)

To check a gap yourself: in the `Instruction` table, filter to the gap's time window and look
at the per-engine opcode mix — all `DRAIN`/`NOTIFY`/`EVENT_SEMAPHORE` with no `MATMUL`/DMA means
a sync bubble; a run of DMA packets or `Vector` ops means real memory/compute work.

---

## Porting your own model

**The porting task is in [`TASK_porting_Qwen2VL.md`](TASK_porting_Qwen2VL.md)**: port
Qwen2-VL-2B to Trainium and LoRA fine-tune it, with the milestones, their definitions of
done and the porting guide. The original HF implementation is in
`train/porting_qwen/reference/qwen2_vl/`, and the image ships the Qwen weights in
`../qwen2_vl`.

Or pick your own target — any small model (e.g. SmolLM2-360M or SmolVLM2-500M). Open this
repo with **claude-code** and point it at
[`TASK_porting_SmolVLM2.md`](TASK_porting_SmolVLM2.md), a step-by-step porting guide (the
Neuron gaps to close, the torchtitan 0.3.0 API map, and the pitfalls to avoid). The
reference ports in `train/smolvlm2/` and `train/llama3/` are the templates to imitate.
