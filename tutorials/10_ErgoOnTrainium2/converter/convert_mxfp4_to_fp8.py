# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""Ergo MXFP4 -> Trn2 FP8 (e4m3, max 240) with per-output-row fp32 scale.
Weight W[e,r,c] = fp4(c) * 2^(blk_exp-127). We store fp8 = fp4 * 2^(blk_exp-row_max_exp) * 32 (max 192)
and row_scale = 2^(row_max_exp-127)/32, so W ~= fp8 * row_scale. FP8 bytes are written as float8_e4m3fn
(bit-identical to e4m3 for |x|<=240). Usage: convert.py SRC DST [shard_idx ...] [--verify]"""
import sys, os, json, glob, numpy as np, torch, ml_dtypes
from safetensors import safe_open
from safetensors.torch import save_file
from multiprocessing import Pool
LUT = np.array([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6], np.float32)
CH = 8  # experts per chunk

def dequant_rows(packed, sc):  # packed u8 [e,r,c/2], sc u8 [e,r,c/32] -> f32 [e,r,c] (reference)
    lo, hi = packed & 15, packed >> 4
    v = np.stack([LUT[lo], LUT[hi]], -1).reshape(*packed.shape[:2], -1)
    f = np.ldexp(1.0, sc.astype(np.int32) - 127).astype(np.float32)
    return (v.reshape(*sc.shape, 32) * f[..., None]).reshape(v.shape)

def convert(packed, sc, verify=False):
    e, r, _ = packed.shape
    lo, hi = packed & 15, packed >> 4
    v = np.stack([LUT[lo], LUT[hi]], -1).reshape(e, r, -1)
    nb = sc.shape[-1]
    s = sc.astype(np.int32); emax = s.max(-1)
    fac = np.ldexp(32.0, s - emax[..., None]).astype(np.float32)
    w = (v.reshape(e, r, nb, 32) * fac[..., None]).reshape(e, r, -1)
    q = w.astype(ml_dtypes.float8_e4m3)
    rs = np.ldexp(1.0, emax - 127).astype(np.float32) / 32
    stat = None
    if verify:
        deq = q.astype(np.float32) * rs[..., None]
        ref = dequant_rows(packed, sc)
        nz = ref != 0
        flushed = int(((q.astype(np.float32) == 0) & nz).sum())
        rel = np.abs(deq - ref)[nz] / np.abs(ref[nz])
        stat = dict(max_rel=float(rel.max()), flushed=flushed, nonzero=int(nz.sum()))
    return torch.from_numpy(q.view(np.uint8).copy()).view(torch.float8_e4m3fn), torch.from_numpy(rs), stat

def do_shard(args):
    src, dst, fn, verify = args
    out = {}; log = []
    with safe_open(f"{src}/{fn}", "pt") as f:
        keys = list(f.keys())
        for k in keys:
            if k.endswith("_scale") and k[:-6] in keys: continue
            t = f.get_tensor(k)
            if t.dtype == torch.uint8 and k + "_scale" in keys:
                sc = f.get_tensor(k + "_scale").numpy(); p = t.numpy()
                qs, rss = [], []; st = None
                for i in range(0, p.shape[0], CH):
                    q, rs, s = convert(p[i:i+CH], sc[i:i+CH], verify and i == 0)
                    qs.append(q); rss.append(rs); st = st or s
                out[k] = torch.cat(qs).contiguous(); out[k + "_scale"] = torch.cat(rss).contiguous()
                log.append((k, st))
            else:
                out[k] = t.contiguous()
    save_file(out, f"{dst}/{fn}", metadata={"format": "pt", "fp8": "e4m3(max240) bytes as e4m3fn; *_scale = per-row fp32"})
    return fn, log

if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    verify = "--verify" in sys.argv
    src, dst = a[0], a[1]; os.makedirs(dst, exist_ok=True)
    files = sorted(os.path.basename(p) for p in glob.glob(f"{src}/model-*.safetensors"))
    if len(a) > 2: files = [files[int(i)] for i in a[2:]]
    with Pool(min(32, len(files))) as pool:
        for fn, log in pool.imap_unordered(do_shard, [(src, dst, f, verify) for f in files]):
            print(fn, flush=True)
            for k, st in log:
                if st: print("  ", k, st, flush=True)
    for fn in ("model.safetensors.index.json",):
        pass
