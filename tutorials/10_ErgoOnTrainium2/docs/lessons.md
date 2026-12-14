# Lessons and traps
1. **LNC default is 1.** vllm-neuron sets `NEURON_LOGICAL_NC_CONFIG` to 1 if unset (`hardware_config.py`,
   `vllm_neuron/__init__.py`), and the NKI launch grid, compiler flag and runtime all read it. `--additional-config
   '{"logical_nc_config": 2}'` is not enough; export `NEURON_LOGICAL_NC_CONFIG=2` before the process starts.
   At LNC=1 decode MoE fails with "Required psum banks for down projection: 16 ... limit 8" (the token-tile clamp in
   `all_expert_impl.py` rounds a 64-token limit up to 128).
2. **SWA block table 640 vs 768.** For window 512 the runner sizes the sliding-window block table to 640 tokens; at LNC=2
   the decode kernel shards s_prior across two cores and 320 is not a multiple of 128. The patch in
   `patches/vllm-neuron/` rounds the width up to a multiple of `2*lnc*128` (768). The model also keeps a KV-spec window
   of 640 for local layers; the real 512 window is applied by the mask (`swa_start_pos_ids`), so results are unchanged.
3. **Segmented prefill needs supported chunk sizes.** Prefill over prior context (chunked prefill, prefix caching) uses the
   segmented attention kernel. It is enabled by default only when `max_num_batched_tokens` is in {512, 1024, 2048, 4096, 8192}
   (and below `max_model_len`), or when `kv_segment_size_buckets` is set. With 128, the second chunk attends only to its
   own tokens. Query chunks must be multiples of 128.
4. **fp8 KV cache.** Plain fp8 KV turns segmented prefill off; it needs `fp8_packed_kv` (packed K layout) and model support.
5. **Logprobs and sampling.** Use `--max-logprobs 0`: logprobs make the model gather full logits instead of sampling on device
   (`model/ergo/model.py`, `_gather_logits`). Sampler padding behaviour with logprobs enabled: TODO (not documented here yet).
6. **Seed.** The on-device sampler cannot honor a per-request seed; the platform patch accepts and ignores it instead of
   rejecting the request.
7. **Compile and start-up time.** The validated small config took about 23 minutes from process start to a serving API
   (single observation, includes compile). Raise `VLLM_NEURON_COMPILATION_TIMEOUT` (7200 used) and
   `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS` (1800 used); larger bucket matrices take longer (not measured).
8. **Checkpoint config.** The FP8 checkpoint's `config.json` still says `quantization_config: mxfp4`; remove it in the serving
   copy (`scripts/make_model_dir.sh`) so vLLM does not try an MXFP4 path.
9. **Decode MoE token tile.** The all-expert decode kernel handles 128-token tiles; the model wraps it with a smaller
   per-call cap. Tokens per call are SBUF-bound (estimated a few hundred; not measured).
10. **Hardware-specific e4m3.** Trainium e4m3 has max 240; FP8 bytes are stored in `float8_e4m3fn` tensors and viewed as the
    kernel's e4m3 type in the MoE wrapper (`moe_tkg_wrapper.py`).
