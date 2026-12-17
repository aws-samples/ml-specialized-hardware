# MXFP4 -> FP8 converter
`python convert_mxfp4_to_fp8.py SRC DST [shard_index ...] [--verify]`

- Reads every `model-*.safetensors` in SRC (or only the listed shard indices) with a pool of up to 32
  worker processes, one shard per worker.
- Expert tensors stored as MXFP4 (packed u8 + `<name>_scale` per-32 block exponents) become e4m3 bytes
  (stored as `float8_e4m3fn`, bit-identical to Trainium e4m3 for |x| <= 240) plus one fp32 scale per output
  row, saved as `<name>_scale`. Block exponents are rebased to the row maximum; very small blocks can lose bits.
  All other tensors are copied unchanged.
- **It does not copy** `config.json`, `model.safetensors.index.json`, tokenizer files or `chat_template.jinja`.
  Copy them from the source checkpoint yourself (the tensor names are unchanged, so the index stays valid).
- `--verify` dequantizes the first 8-expert chunk of each converted tensor again and prints
  `max_rel` (largest relative error on non-zero weights), `flushed` (non-zero weights that became 0) and
  `nonzero`. The conversion is not guaranteed lossless, so keep this output for a few shards.
- Requires `numpy`, `ml_dtypes`, `torch`, `safetensors`; allow several GB of RAM per worker.
