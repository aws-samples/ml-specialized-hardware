# Ergo on Trainium2

**A 1.1-trillion-parameter coding model on one `trn2.48xlarge`, behind an OpenAI-compatible API.**

```
  Amazon-FMR/Ergo (MXFP4, 626 GB)
          |   convert: fold block exponents into FP8 + one fp32 scale per row
          v
  FP8 shards (1.1 TB)  -->  16 Trainium2 chips, 64 logical cores, 4 experts each
          |                       patched NKI MoE kernels + vLLM-Neuron
          v
  http://127.0.0.1:8000/v1   chat | tool calls | reasoning | streaming
```

`Amazon-FMR/Ergo`: 64 layers, 256 experts (top-8), about 55B active parameters per token. It ships in 4-bit and
Trainium2 has no 4-bit matmul path. This repo holds the patches, converter and checks that got it running anyway.

**Status: v0.2, work in progress.** Not an official AWS product or support statement. `STATUS.md` lists what is and
is not validated.

**In short:** one node serves the full model with tool calling at 11 tok/s for a single request and about 340-385 tok/s aggregate across 48 concurrent requests. Prefill is serialized and KV memory limits long-context concurrency (see Known limitations). Terms: *TTFT* = time to first token, *TPOT* = time per output token, *stream* = one in-flight request.

## Results (measured)
**Recommended config** (48 sequences): `max_num_seqs 48`, `max-model-len 32768`, prefix caching on, KV 3.75 GiB per core,
`num_batched_tokens_buckets [128,256,512,1024]`. Prompts of 500 tokens, 200 generated.

| Concurrent streams | Aggregate decode | TPOT median | Worst TTFT |
|---|---|---|---|
| 1 | 11.2 tok/s | 90 ms | 0.6 s |
| 16 | 160.8 tok/s | 123 ms | 9.7 s |
| 40 | 281 tok/s | 202 ms | 24.3 s |
| 48 | 338 tok/s | 215 ms | 29.1 s |

- **Shared-prefix agents** (3000 shared + 200 unique tokens): 8 agents cold, TTFT median 7.7 s; warm, **1.9 s** (max 3.0 s). 24 agents warm: median 4.9 s, TPOT 187 ms.
- **Tool calling:** tool call, then an answer from the tool result, works end to end (reasoning split out).
- **Long context:** decode stays at about 89 ms/token from 4K to 199K cached tokens (measured on an earlier config). Needle test passes at 1.5K, 3K and 6.5K tokens through chunked prefill. Prefill runs at about 1000 tok/s.
- **Fit:** 16.92 GiB used per logical core after weight load, of 24 GiB.
- **Reference match:** top-1 token agrees with an independent FP32 CPU reference on 2 test prompts. On an 8-token greedy decode, 7 of 8 tokens match and the 8th differs (a near-tie; the unpatched and patched builds give the same token).
- **Cold start:** about 26 minutes with warm caches (about 100 s weights, about 10 min tracing, about 13 min warmup).

![Measured results](docs/img/ergo_trn2_results.png)
Regenerate with `python -I docs/make_chart.py docs/img/ergo_trn2_results.png`.

## How performance improved
![Performance progression](docs/img/ergo_trn2_progress.png)

| Build | What changed | Result (measured) |
|---|---|---|
| **Initial** (first working) | 40 seqs, KV 2.76 GiB per core (pool 313K tokens), 3 token buckets | 89 ms/token single stream; about 304 tok/s at 40 streams (192-210 ms/token); 104 s worst burst TTFT under the stock scheduler |
| **48 sequences** | `max_num_seqs 48`, KV 3.75 GiB (pool 425,845 tokens), scheduler override | 340 tok/s at 48; warm 8-agent shared-prefix TTFT median 3.1 s; 24 agents 8.0 s |
| **+ 256 bucket** (recommended) | + 256 token bucket (smaller prefill chunks no longer pad to 512) | 338 tok/s at 48; warm 8-agent TTFT median **1.9 s** (-39%); 24 agents 4.9 s (-39%) |
| **+ optional speedups** | + decode MoE weight-DMA kernel, merged all-reduce | **74 ms/token** single stream (-18%); **385.5 tok/s** at 48 (+14%); kernel 0.790 to 0.584 ms at 4 tokens |

The 256 bucket helps shared-prefix first-token waits and leaves decode unchanged. The kernel and all-reduce patches help decode and leave burst first-token waits unchanged. A restart takes about 26 minutes with warm caches, Reduced-layer (4-layer) models restart in minutes and were used to A/B kernel changes. Regenerate the chart with `python -I docs/make_progress_chart.py docs/img/ergo_trn2_progress.png`.

## Optional decode speedups (measured, not the default)
Two small patches cut single-stream decode from 90 to 74 ms/token and raise 48-stream throughput from 338 to 385 tok/s.

| | Recommended config | With both optional patches |
|---|---|---|
| 1 stream | 11.2 tok/s, TPOT 90 ms | **13.6 tok/s, TPOT 74 ms** |
| 16 concurrent | 160.8 tok/s | 184.4 tok/s |
| 40 concurrent | 281 tok/s | 315.8 tok/s |
| 48 concurrent | 338 tok/s | **385.5 tok/s** |

- `patches/optional/nki-library-moe-tkg-weight-dma.patch`: the decode MoE kernel was DMA-bound (160-240 of about 358 GB/s per core). Weight copies grow from 0.5-1 MB to 2 MB with a 3-deep buffer ring. Standalone kernel time at the Ergo per-rank shape: 0.790 to 0.584 ms at 4 tokens, 0.869 to 0.697 ms at 32; kernel tests pass. A second DMA queue gave no gain. Written against the tree after `patches/nki-library/0001`; Verified to apply (`git apply`) on top of `0001` on `nki-library` main `7c9c531` (2026-11-30).
- `patches/optional/apply_ar_merge.py`: with `ERGO_AR_MERGE=1`, the routed and shared TP all-reduces in decode become one. Its gain is not measured separately.
- `patches/optional/nki-library-moe-cte-skip-empty-blocks.patch` + `patches/optional/vllm-neuron-ergo-cte-hybrid.patch` (set `ERGO_CTE_HYBRID=1`): prefill MoE runs only the real blocks instead of executing padding blocks. Cold prefill about 3x faster (about 985 to 3,000-3,200 tok/s; a 125K-token prompt from about 168 s to about 43 s). 4-layer output is bit-identical; the added kernel tests pass on trn2 (10 new, 23 existing fast tests). Details and long-context concurrency results: `docs/prefill_findings.md`.
- **Caveat:** against the default build, 64-token greedy outputs are identical on 4 of 6 prompts and diverge on 2 (at token 5 and 45). That is not shown to be harmless, so these stay optional. Needle test passes 4/4 on the patched build. Burst first-token waits do not improve.
- The kernel files must go into the tree the server imports from (`PYTHONPATH`) and the compile cache must be cleared, or the old kernel keeps running.

## Why single-stream decode is slow, and the headroom
A single request decodes at 74-90 ms/token. Estimates below are derived from the kernel profile and ablations, not measured end to end.
- **MoE kernel, about 37 of 74 ms (patched).** The decode kernel is memory-bandwidth bound and reads all 4 experts on every rank, although a single token needs only 8 of 256 experts (so about 87% of ranks read their experts for nothing).
- **Everything else, about 37 ms:** attention, norms, router, collectives, the dense layer, sampler and host overhead, roughly 0.5 ms per layer.
- **Headroom: about 2x at one stream (to roughly 40-45 ms/token, 22-25 tok/s).** MoE kernel to the bandwidth limit: 6-11 ms. Selective-expert execution (read only active experts; needs a kernel that supports the per-expert norm): 15-25 ms, and only at low concurrency, since at 48 streams nearly all experts are active. Fewer collectives and host overhead: 3-8 ms.
- **Aggregate throughput** gains are smaller (about +10-15% from kernel tuning); concurrency above 48 is not measured. A 10x single-stream speedup is not supported by these numbers.

## Architecture
**Request path**
```mermaid
flowchart LR
    C["Coding agent<br/>(OpenAI API client)"] -->|"/v1/chat/completions<br/>tools, streaming"| S
    subgraph H["trn2.48xlarge host"]
        S["vLLM OpenAI server<br/>+ ergo plugin:<br/>renderer, tool-call parser,<br/>reasoning parser"] --> E["vLLM-Neuron engine<br/>scheduler, paged KV,<br/>segmented prefill"]
        E --> M["Ergo model (patched)<br/>TP64 / EP64, LNC=2"]
    end
    M --> N["16 Trainium2 chips<br/>64 logical cores x 24 GiB"]
```

**One decoder layer** (x64; every 4th layer is global NoPE attention, the rest use a 512-token window)
```mermaid
flowchart TB
    X["residual (fp32)"] --> A["sandwich norm -> attention<br/>TP64, KV heads replicated 8x"] --> X2["residual"]
    X2 --> R["sandwich norm -> sigmoid router<br/>top-8 of 256 (bias for selection only)"]
    R --> P["prefill: moe_cte NKI kernel"]
    R --> D["decode: moe_tkg all-expert NKI kernel"]
    P --> F["relu(x @ up)^2 @ down, FP8 weights x row scale<br/>per-expert RMSNorm, then router weight x 2.828"]
    D --> F
    F --> Y["+ shared expert -> residual"]
```
Prefill and decode read the same compact up/down expert copy; no gate half is stored.

**Memory per logical core (24 GiB):** about 16.9 GiB weights (4 FP8 experts plus the attention slice, norms and embeddings), about 3.7 GiB paged bf16 KV, about 3.4 GiB runtime and headroom.

## Why this was not a drop-in
Seven obstacles; longer versions in `docs/lessons.md`.

1. **No 4-bit on Trn2.** MXFP4 matmul is a Trn3 feature. The converter folds each 32-value block exponent into FP8 values plus one fp32 scale per output row. Checked against the source on all 32,256 expert tensors: bit-exact except 3 down_proj experts (layer 5 expert 206, layer 61 expert 174, layer 62 expert 74), where a block sits more than about 13 exponents below its row maximum and flushes to zero: 159,360 weights, 1.7e-7 of all weights. `validation/verify_conversion.py` repeats the check on a sample.
2. **The experts are not gated.** They compute `relu(x @ up)^2 @ down` with a per-expert RMSNorm before the router weights. Stock MoE kernels assume gated SwiGLU; the patches add the non-gated path to both prefill and decode kernels.
3. **An unused gate half would not fit.** The kernels' padded layout doubles expert memory; the compact up-only layout is what makes the model fit.
4. **LNC=1 is the silent default.** Set `NEURON_LOGICAL_NC_CONFIG=2` before anything imports the plugin.
5. **A 512 window does not divide evenly at LNC=2.** The sliding-window block table rounds to 640 tokens and breaks decode attention; the patch rounds it to the next valid size.
6. **Chunked prefill quietly forgets.** If `max_num_batched_tokens` is not 512/1024/2048/4096/8192, the second chunk does not see the first. No error, wrong answers.
7. **A tensor on the wrong device.** One index tensor built on the Neuron device made the q/k path NaN ("the same token, forever").

## Repo map
| Path | What it is |
|---|---|
| `converter/` | MXFP4 to FP8 converter with a `--verify` mode |
| `patches/nki-library/`, `patches/vllm-neuron/` | Default patches: MoE kernels and tests; Ergo model, FP8 expert plumbing, window fix |
| `patches/optional/` | Optional speedups (see above); not applied by `scripts/apply_patches.sh` |
| `serving/` | Tool-call and reasoning parsers, control-token-safe renderer, serve scripts, clients |
| `validation/` | CPU golden, comparison scripts, needle test, conversion checks, expected top-5 tokens |
| `benchmarks/` | Load, prefix, tool-loop, golden-token and output-diff scripts |
| `docs/` | Sizing tables, lessons learned |

## Sizing
KV cache is the limit, not the weights. At TP64 each of the 8 KV heads is replicated 8 times, so every core holds a full copy of its slice.
The measured working budget is **3.75 GiB per core**, which gives a pool of **425,845 tokens** (server log, 32K config). 2.76 GiB (313K tokens) also runs; 5.16 GiB crashed, because the Neuron runtime needs about 1.9 GiB on top of the tensors.

| Sessions that fit in the 425,845-token pool (derived) | |
|---|---|
| 8K-token agent sessions | about 52 |
| 32K-token sessions | 13 (the log reports 13.0x) |
| 200K-token sessions | 2 |

Many concurrent streams that each generate very long outputs (for example 200K tokens) do not fit on one node today, because long outputs count against the same pool. Options: fp8 KV (about 2x, so about 850K tokens, derived; needs about 40 lines in the Ergo attention code plus a recompile, not done), decode context parallelism, KV offload, or a second node. The stock scheduler also caps running requests at pool / `max_model_len` (13 at 32K); the 48-sequence results above use the experimental override. See `docs/sizing.md`.

## Requirements
- 1x `trn2.48xlarge` (16 chips, 64 logical NeuronCores at LNC=2, 24 GiB HBM each).
- Neuron DLAMI venv with vLLM 0.32 (`aws_neuronx_venv_pytorch_inference_vllm_0_32_0_*`): `neuronx-cc 2.29.16866`, `nki 0.8.0`, `libtorch-neuronx-lite 2.13.0.1.0`, `vllm 0.32.0`, `vllm-neuron 0.32.0.1.3.0`, `torch 2.13.0+cpu`, `transformers 5.17.0`, `safetensors 0.8.0`, `aws-neuronx-runtime-lib 2.36.8`, `aws-neuronx-collectives 2.36.0`, `aws-neuronx-dkms 2.32.6.0` (Ubuntu 24.04).
- At least 3 TB local NVMe: MXFP4 checkpoint (626 GB per the model card), FP8 conversion (1.1 TB), compile cache. About 2 TB host RAM is available on this instance type.

## Deploy
All paths use `$WORK`, a directory on the NVMe.
1. **Get the model.** Download `Amazon-FMR/Ergo` from Hugging Face (accept its license first).
2. **Convert.** `python converter/convert_mxfp4_to_fp8.py SRC DST [--verify]` (see `converter/README.md`). The converter does not copy `config.json`, the tokenizer files, `chat_template.jinja` or `model.safetensors.index.json`; copy them from the source checkpoint into DST before step 3.
3. **Serving dir.** `scripts/make_model_dir.sh DST $WORK/Ergo-serve` makes symlinks to the FP8 shards with `quantization_config` removed.
4. **Apply patches.** `scripts/apply_patches.sh $WORK` clones `nki-library` at `7c9c531` and `vllm-neuron` at `77f7d03` and applies `patches/*/*.patch`; it prints the `PYTHONPATH` to use (patched `nkilib` first).
5. **Plugin.** Put `serving/ergo_vllm_plugin` on `PYTHONPATH` (registers the `ergo` tokenizer mode, tool-call parser and reasoning parser).
6. **Serve.** `serving/serve_recommended.sh` reproduces the recommended config below (48 sequences, 32K, prefix caching on, `ERGO_KV_CONCURRENCY_OVERRIDE=48`, `VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.17`). `serving/serve_validated.sh` is the small 8K/4-sequence config; `serving/serve_template.sh` is the parameterised version (`PREFIX_CACHING=1` turns prefix caching on). Key settings: `NEURON_LOGICAL_NC_CONFIG=2`, `--max-logprobs 0`, `--tensor-parallel-size 64 --enable-expert-parallel`, `--tokenizer-mode ergo`, `--max-num-seqs 48 --max-model-len 32768`, prefix caching, and in `--additional-config`:
   `{"logical_nc_config": 2, "neuron_config": {"kv_segment_size_buckets": [1024], "num_batched_tokens_buckets": [128, 256, 512, 1024], "num_seqs_buckets": [4, 16, 48]}}`.
   The last token bucket (the chunk size) must stay one of 512/1024/2048/4096/8192; `serve_template.sh` takes the list as `TOKEN_BUCKETS`. Edit the `/path/to/...` placeholders in `validation/` and `serving/ergo_vllm_plugin/tests` for your layout. Run `scripts/preflight_check.sh` first (devices, LNC=2, versions, disk, patches, timeouts, loopback-only bind).
7. **Smoke test.** `python serving/ergo_vllm_plugin/client/smoke_client.py` and `validation/needle.py`.

## Known limitations
- **Prefill is serialized:** the scheduler runs one prefill sequence per step (`max_prefills_per_batch=1`, `scheduler.py:322`), so worst TTFT grows with concurrency (24 s at 40, 29 s at 48). Batched prefill needs scheduler, runner and attention-kernel changes.
- **KV-bound:** long-context concurrency is limited by the KV pool (see Sizing). Not measured: 200K max length under load, fp8 KV, longer generations.
- **Prefix caching is experimental:** hit length is unreliable (the hybrid cache needs both global and window blocks at the hit boundary) and cached outputs are not always identical to uncached ones (looks like bf16 noise, not proven).
- **Scheduler override:** runs above 9 concurrent requests at 32K need the experimental override (`patches/vllm-neuron/0002-*`, `ERGO_KV_CONCURRENCY_OVERRIDE`); the stock cap prevents KV-pool deadlock, so the override can deadlock if many long sessions exhaust the pool.
- `patches/vllm-neuron/0003-*` removes the `ERGO_DEBUG_NKI` / `ERGO_ABLATE` debug hooks from the model file.
- Ergo's strict thinking mode is not ported. Per-request `seed` is accepted and ignored (on-device sampler).

## License notes
Code written for this tutorial is MIT-0 (the license of this repository). The patches modify Apache-2.0 projects (`aws-neuron/nki-library`, `vllm-project/vllm-neuron`) and keep their license headers; see `NOTICE.md`. The Ergo weights and tokenizer are under the Amazon Ergo open-weight license on the Hugging Face model card; nothing from the model is redistributed here.
