# Status and changelog

## v0.3 (snapshot 2026-12-10)
Config: max_model_len 32768, 40 sequences, KV pool 313,110 tokens, prefix caching on, `ERGO_KV_CONCURRENCY_OVERRIDE=40` (experimental scheduler patch). 500-token prompts, 200 output tokens, no sharing:

| concurrent | ms per token (median) | aggregate decode tok/s | worst TTFT |
|---|---|---|---|
| 1 | 89 | 11.3 | 0.7 s |
| 16 | 126 | 157 | not recorded |
| 40 | 192 (131 to 250) | 303.7 | 24 s |

End-to-end load test (ergo-serving, APC server, unique ~500-token prompts, outputs 100/200 tokens, 0 errors):

| level | TTFT p50 / max | TPOT p50 / p90 | aggregate tok/s (end-to-end) |
|---|---|---|---|
| 1 | 1.0 / 1.5 s | 90 / 91 ms | 10.2 |
| 4 | 2.4 / 3.0 s | 97 / 109 ms | 28.5 |
| 16 | 7.5 / 11.8 s | 132 / 174 ms | 75.3 |
| 40 | 16.1 / 27.7 s | 210 / 321 ms | 111.7 |
| 40 at t=0 (ramp) | 18.3 / 29.7 s | 210 / 323 ms | 107.5 |

The two aggregate figures differ because of what they measure: 303.7 tok/s is steady decode with 40 streams generating and no prefill in flight (server log window); 111.7 tok/s is total tokens over total wall time, including arrival, serialized prefill (about 0.7 s per request) and short outputs. For long outputs the steady-decode figure dominates; for short agent calls the end-to-end figure is closer.

Prefix caching: 16K-token repeat 16.4 s -> 0.2 to 0.7 s on a hit; hit length unreliable, hit output not always identical to uncached (6 of 8 identical on natural code, 1 of 4 on random token ids). 40 requests sharing a 3K system prompt: median TTFT 76 s -> 24 s, TPOT 864 -> 335 ms, wall 158 s -> 56 s. No preemption observed; pool exhaustion with the override not tested. Needle test passes 4/4 cold and cached. Conversion check: sample bit-exact, full sweep pending. Source: ergo-autoport run reports; I have not independently re-run them.

## v0.2 (snapshot 2026-12-09)
Config A (max-model-len 32768, 40 sequences, decode buckets 4/16/40, prefill buckets 128/512/1024, KV pool 313,110 tokens at 2.76 GiB per core), 500-token prompts, 200 output tokens:

| concurrent | ms per token | aggregate tok/s | worst TTFT |
|---|---|---|---|
| 1 | 89 | 11.3 | 0.7 s |
| 4 | 95 | 44.9 | 2.4 s |
| 40 requests sent at once | about 112 (at roughly batch 9) | about 66 wall-clock (8000 tokens / 121 s) | 104 s |

**Correction:** an earlier version of this table listed derived aggregates of about 140, 285 and 357 tok/s for 16, 32 and 40 streams. That was wrong. The vllm-neuron scheduler caps running requests at KV pool / max_model_len (313K / 32K = 9), so the 40 requests ran about 9 at a time in 5 waves. The 200K config (pool 353K / 204800) caps at 1 and serializes everything. A scheduler override that admits by actual need is being tested.

Batch 1 decode is 89 / 89 / 88 ms per token at 4K / 16K / 31K cached tokens; prefill is about 1000 tok/s. Compile and warmup 1690 s. A 5.16 GiB KV budget crashed on first requests (device allocation failure); 2.76 GiB works. Pending: 200K max length, load test and agent loop, prefill batching.

## v0.1 (snapshot 2026-12-09)

Done:
- Kernel patches (compact up-only expert layout, SquaredReLU, per-expert output RMSNorm) with unit tests
  in `patches/nki-library/`.
- Ergo model in vLLM-Neuron (`patches/vllm-neuron/`), 64 layers, TP64 + EP64, LNC=2.
- MXFP4 -> FP8 converter with a `--verify` mode.
- Serving plugin (tokenizer mode, renderer, tool-call and reasoning parsers) with tests.
- Server up on the validated config (max-model-len 8192, 4 sequences, 1024-token prefill bucket); about 23 minutes cold start.
- FP32 CPU golden for 64 layers (prompt A and B, plus 8 greedy decode steps).

Pending (placeholders, no estimates):
- 64-layer device accuracy vs golden: last-token logits on 2 prompts. Top-1 matches; promptA top-5 on the server 41.5/41.0/38.75/37.75/37.0 vs bf16-emulated CPU 41.90/40.92/38.85/37.88/37.86 vs fp32 CPU 42.43/41.40/39.45/38.89/38.28. promptB top-5 on the server 1.85/1.36/1.12/0.73/0.69 vs bf16-emulated 2.94/2.40/2.15/2.08/2.07 vs fp32 3.95/3.43/3.23/3.15/2.93: about 1 nat below the bf16 emulation, not yet explained (the emulation does not quantize expert activations to MXFP8 and keeps an fp32 softmax). Top1-top2 gaps barely move, so rankings are stable. KL over a larger prompt set: TODO
- Config A (larger max-model-len, more sequences) bring-up and compile time: TODO
- High-concurrency load with long generated context: not measured
- Decode tokens/s, TTFT at 8K and 32K: TODO
- Tool-calling end-to-end demo numbers: TODO
- fp8_packed KV cache and prefix caching: not started
- MXFP4 -> FP8 conversion check, full sweep: all 32,256 expert tensors (63 layers x 256 experts x up/down, 9.18e11 non-zero weights) compared with the source. Bit-exact (max relative error 0) except 3 down_proj experts: layer 5 expert 206 (128 weights flushed), layer 61 expert 174 (72,029), layer 62 expert 74 (87,203). Each has a block more than about 13 exponents below its row maximum, which flushes to zero in FP8. Total 159,360 flushed weights, 1.7e-7 of all weights; no values above 240, none non-finite. 1023 non-quantized tensors identical. The effect on model quality of those 3 experts was not measured.
