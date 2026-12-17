# Status and changelog

## Unreleased
- Optional decode speedups in `patches/optional/` (MoE weight-DMA kernel patch; `apply_ar_merge.py` for the merged routed+shared all-reduce), measured, see README. README rewritten to be shorter. Added benchmark and validation scripts (golden_check, gen_compare, prefix_test, tool_test, verify_conversion, verify_experts).

## v0.1 (snapshot 2026-12-09)
Numbers in this repo are v0.1. Config A and the 40-concurrent-request results are pending.

Done:
- Kernel patches (compact up-only expert layout, SquaredReLU, per-expert output RMSNorm) with unit tests
  in `patches/nki-library/`.
- Ergo model in vLLM-Neuron (`patches/vllm-neuron/`), 64 layers, TP64 + EP64, LNC=2.
- MXFP4 -> FP8 converter with a `--verify` mode.
- Serving plugin (tokenizer mode, renderer, tool-call and reasoning parsers) with tests.
- Server up on the validated config (max-model-len 8192, 4 sequences, 1024-token prefill bucket); about 23 minutes cold start.
- FP32 CPU golden for 64 layers (prompt A and B, plus 8 greedy decode steps).

Pending (placeholders, no estimates):
- 64-layer device accuracy vs golden (KL / top-1): TODO
- Config A (larger max-model-len, more sequences) bring-up and compile time: TODO
- High-concurrency load with long generated context: not measured
- Decode tokens/s, TTFT at 8K and 32K: TODO
- Tool-calling end-to-end demo numbers: TODO
- fp8_packed KV cache and prefix caching: not started
- Lossless check of the MXFP4 -> FP8 conversion: the converter reports max relative error and the count of
  values flushed to zero with `--verify`; results to be recorded here: TODO
