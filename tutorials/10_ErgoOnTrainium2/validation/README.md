# Validation
## FP32 CPU golden (no accelerator needed)
`golden.py OUTDIR [emu]` runs the first 8 layers in fp32 on CPU from the FP8 checkpoint (dequantized), with 2 prompts:
promptA = token ids [1..8]; promptB = `torch.randint(0, 262144, (40,), Generator().manual_seed(0))`. `emu` rounds to bf16 at
the points the device path does. `full64.py` runs all 64 layers (resumable, per-layer checkpoints; about 1.5 hours per
prompt on a large CPU) and 8 greedy decode steps. `decode.py` is the 600-token prompt decode check with and without the
512 window (window demonstrably changes the logits). `ref_cpu.py` is a standalone CPU reference used for layer-by-layer
comparison; `compare.py` / `run_cmp.py` compare device dumps to it. These scripts expect to be edited for local paths
(the checkpoint directory is read from the first lines of each script).
`expected_top5.txt` lists the fp32 last-token top-5 token ids and logits to compare against.

## Compare recipe
1. Run the same prompt on the device model (single prefill, batch 1) and dump final logits.
2. Compare top-20 logits against the golden: report max abs diff, KL(golden || device) on the softmax, top-1 match,
   and top-20 overlap. Seen so far (4 layers, decode): KL 2e-4 to 1.3e-2, top-20 overlap 18-20/20, one near-tie top-1
   flip (KL 4e-5). Do not treat KL < 1e-2 on 4 layers as a pass for 64 layers: the 64-layer comparison is pending.
3. Window check: repeat with the 512 window disabled; logits should differ (max |diff| about 2-4 in the fp32 golden).

## Needle test
`needle.py` (needs a running server on 127.0.0.1:8000) hides a 4-digit code in filler text at several lengths/positions
and asks for it back with greedy decoding. Use prompts under the server's max-model-len.

## Loader / sizing
`ergo_rank_loader.py plan --all` prints per-rank HBM budgets; `convert` slices one rank's weights from the FP8 checkpoint.
