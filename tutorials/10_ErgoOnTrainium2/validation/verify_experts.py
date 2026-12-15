# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""Targeted check: python -I verify_experts.py SRC DST layer:expert[,layer:expert...]  (down_proj, MXFP4 -> FP8)."""
import sys, glob, os, torch
from safetensors import safe_open
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
LUT = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)
BL = torch.stack([LUT[torch.arange(256) & 15], LUT[torch.arange(256) >> 4]], -1)
src, dst = sys.argv[1], sys.argv[2]
for spec in sys.argv[3].split(","):
    L, e = map(int, spec.split(":")); key = f"layers.{L}.feed_forward.down_proj"
    for f in sorted(glob.glob(f"{src}/*.safetensors")):
        fn = os.path.basename(f)
        with safe_open(f, "pt") as fs:
            if key not in fs.keys(): continue
            p = fs.get_slice(key)[e:e+1]; sc = fs.get_slice(key + "_scale")[e:e+1]
        with safe_open(f"{dst}/{fn}", "pt") as fd:
            q = fd.get_slice(key)[e:e+1]; rs = fd.get_slice(key + "_scale")[e:e+1]
        ref = (BL[p.long()].reshape(*sc.shape, 32) * torch.pow(2.0, sc.float() - 127)[..., None]).reshape(*q.shape)
        deq = q.float() * rs[..., None]
        nz = ref != 0
        print(f"layer {L} expert {e} ({fn}): values={ref.numel()} exact_eq={(deq == ref).float().mean():.9f} "
              f"flushed_to_zero={int(((deq == 0) & nz).sum())} max_abs={float((deq-ref).abs().max()):.3e}", flush=True)
        break
    else: print(f"layer {L}: key {key} not found")
