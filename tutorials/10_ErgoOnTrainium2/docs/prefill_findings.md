# Long-context prefill on one trn2.48xlarge: where the time went and the fix

Measured on one `trn2.48xlarge` (TP64/EP64, LNC=2, FP8 weights). Single node, prefix caching on where stated.

## Finding
In the prefill MoE kernel (`moe_cte`), about 64-67% of a chunk was spent in the MoE block loop. The static block count at a
1024-token chunk is 19, of which about 4 are real; the rest are padding blocks that still execute. The block mapping already
returns `conditions` (1 = real block), but the model discarded it.

## Fix (optional patches, off by default)
- `patches/optional/nki-library-moe-cte-skip-empty-blocks.patch` (apply on top of `nki-library/0001`): the existing
  `shard_on_i_hybrid` kernel gets the compact fp8 weight view, `skip_gate_proj` and the per-expert output norm. It runs only the
  real blocks through a dynamic loop.
- `patches/optional/vllm-neuron-ergo-cte-hybrid.patch`: set `ERGO_CTE_HYBRID=1` to pass `conditions` and `num_static_block=0`.
  The flag is read once at import (reading it inside traced code breaks the parallel trace).

## Results
| | Before | With hybrid kernel |
|---|---|---|
| Cold prefill rate | ~985 tok/s (chunk 1024), ~1,190 (chunk 4096) | ~3,000-3,200 tok/s |
| Cold ~125K-token prompt, first token | ~168 s | ~43 s |
| 4-layer single chunk | baseline | -44%, bit-identical output |
| Needle-in-haystack at long context | n/a | 4/4 |
| Decode per request | ~10 tok/s (98 ms/token) | unchanged |

## Long-context concurrency (max length 163,840, prefix caching on, 100K shared prefix, 15 concurrent)
| Phase | TTFT p50 / p95 | Per-request speed | Errors |
|---|---|---|---|
| Cold, single | 43 s | 10.3 tok/s | 0 |
| Warm, prefix cached | 57 s / 70 s | 6.1 tok/s | 0 |
| Mixed, 3 prefixes | 448 s / 820 s | 10.4 tok/s | 0 |

At this length the KV pool (about 310K tokens at `VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.125`) lets only 2 requests run at
once, so the rest queue. A fraction of 0.17 gave a larger pool but ran out of device memory
(`Failed to schedule neff execution ... Allocation Failure`) when the batch-16 decode graph first loaded, so keep 0.125 or lower
when serving long contexts with a 16-sequence bucket.

## Caveats
- Output of the hybrid kernel is bit-identical on the 4-layer test; end-to-end quality was checked only with a needle test.
- Not evaluated: model quality on coding benchmarks.
