# Sizing

## Per-rank weight bytes (derived from tensor shapes; budget 21.6 GiB = 0.9 x 24 GiB)
Compact expert layout, FP8 experts, bf16 for everything else (embeddings are stored f32 in the checkpoint and cast).
| Layout | GiB per rank | Left for KV, activations, scratch, runtime |
|---|---|---|
| TP64 / EP64 / DP1 | 16.92 | 4.68 |
| TP16 x DP4 / EP64 | 18.83 | 2.77 |
| TP8 x DP8 / EP64 | 21.37 | 0.23 (does not fit) |
| TP16 x DP4 with the padded gate+up layout | 26.7 | over budget |
Experts alone are 15.75 GiB per rank (4 experts per rank x 63 MoE layers x 64 MiB). Prefill and decode MoE kernels
must share one compact copy of the expert weights; two copies do not fit.

## KV cache
Per rank, 1 KV head after replication: 512 B per token per layer. Global layers (16 of 64): 8 KiB per token (bf16)
or 4 KiB (fp8). Local sliding-window layers (48, window 512): 12 MiB per sequence (bf16), 6 MiB (fp8), fixed.
Max context per sequence for N concurrent sequences per replica; reserve is an assumed allowance for
activations, compile scratch and runtime (not measured):
| Config | KV budget | 1 seq | 4 | 8 | 16 |
|---|---|---|---|---|---|
| TP64 bf16, 1.0 GiB reserve | 3.68 GiB | 470K | 116K | 57K | 28K |
| TP64 fp8 KV, 1.0 GiB reserve | 3.68 GiB | 942K | 234K | 116K | 57K |
| TP64 bf16, 1.5 GiB reserve | 3.18 GiB | 406K | 100K | 49K | 24K |
| TP64 fp8 KV, 1.5 GiB reserve | 3.18 GiB | 814K | 202K | 100K | 49K |
| TP16xDP4 bf16, 1.0 GiB (per replica) | 1.77 GiB | 226K | 55K | 27K | 13K |
| TP16xDP4 fp8 KV, 1.0 GiB (per replica) | 1.77 GiB | 453K | 112K | 55K | 27K |
Because TP64 replicates each of the 8 KV heads 8x, the node holds only about 0.48M unique tokens in bf16 (about 0.95M in fp8).

## Sessions per node (what this means)
Required KV is roughly (average context tokens x concurrent sessions) x 64 KiB (bf16, unique) or 32 KiB (fp8).
Available at TP64 without sharding the KV: about 235 GiB node-wide but 8x replicated, i.e. about 29 GiB unique.
Examples (bf16, TP64, 1.0 GiB reserve, minus local-layer KV): 4 sessions at ~116K tokens, or 16 sessions at ~28K. These are upper-bound estimates from tensor shapes. The measured working KV budget is lower: 3.75 GiB per core gives a pool of 425,845 tokens (13 sessions at 32K, 2 at 200K, derived); 2.76 GiB gives 313K to 353K tokens. The Neuron runtime needs about 1.9 GiB on top of the tensors, and a 5.16 GiB budget crashed.
Many sessions at 200K tokens (for example 40, which is 8M tokens) do not fit; the options are fp8 KV (2x), decode context parallelism
(up to 8x, needs a sliding-window-capable CP prefill kernel), and prefix caching (saves prefill, not memory).

## Loader
`validation/ergo_rank_loader.py plan --tp 64 --dp 1` prints the table above; `convert` streams one rank's weights
from the FP8 checkpoint (about 19 GiB in 6-7 s per rank on this instance with 16 threads, cold cache; disk about 8 GB/s
single stream, 12.5 GB/s aggregate).

## Scheduler concurrency cap (found 2026-12-10)
The vllm-neuron scheduler computes `max_kv_concurrent = KV pool tokens / max_model_len` and never runs more requests than that, whatever their actual length.

| Config | KV pool | max_model_len | Running requests allowed |
|---|---|---|---|
| 32K, 2.76 GiB | 313,110 tokens | 32,768 | 9 |
| 32K, 3.75 GiB | 425,845 tokens | 32,768 | 13 |
| 200K, 2.76 GiB | 352,959 tokens | 204,800 | 1 (every request serialized, even 500-token ones) |

For a batch of 40 under this rule, max_model_len would have to be about 7.8K or less at a 313K pool (about 10.6K at 425,845 tokens). The cap is intentional upstream: the design doc describes it as KV-cache admission control to prevent deadlock, assuming every request may grow to max_model_len. My override (admit by actual need) removes that protection and relies on vLLM preemption and recompute if the pool runs out; preemption on Neuron is unverified, so a pool-exhaustion deadlock is possible. Use it only with monitoring and with output lengths budgeted against the pool.

Long outputs count against the pool: for example 40 streams each generating 8K tokens is 320K tokens, most of a 313K-425K pool. 200K generated tokens per stream fits about 2 streams at 425,845 tokens.
