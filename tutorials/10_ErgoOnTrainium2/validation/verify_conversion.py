# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""Whole-model check of the Ergo MXFP4 -> FP8 conversion.

Usage: python -I verify_conversion.py SRC DST [--shards 0,5,9] [--workers 2] [--expert-stride N] [--json OUT]

Per shard:
  * every source tensor must exist in DST with the expected shape (quantized: [..,c/2] u8 -> [..,c] fp8,
    block scale [..,c/32] -> per-row fp32 scale [..]); no unexpected extra keys in DST shard.
  * every MXFP4 tensor is dequantized (nibble LUT * 2^(ue8m0-127), block 32) and compared with
    fp8_bytes(e4m3) * row_scale from DST. Stats per tensor class (layer/expert digits -> N).
  * every other tensor (BF16 routers/norms/embeddings, ...) must be bit-identical.
--expert-stride N checks only every N-th chunk of experts per tensor (sampling); default 1 = everything.
"""
import sys, os, re, json, glob, time, argparse
import numpy as np, torch
from safetensors import safe_open
from multiprocessing import Pool

torch.set_num_threads(1)
LUT = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)
# byte -> (low nibble value, high nibble value); same pairing as the converter (lo first)
BYTE_LUT = torch.stack([LUT[torch.arange(256) & 15], LUT[torch.arange(256) >> 4]], -1)  # [256,2]
CH = 2

def cls(k):
    return re.sub(r"\d+", "N", k)

def new_stat():
    return dict(n=0, eq=0, max_abs=0.0, max_rel=0.0, flushed=0, spurious=0, rel_gt_1e3=0, rel_gt_1e2=0, tensors=0)

def merge(a, b):
    for k in ("n", "eq", "flushed", "spurious", "rel_gt_1e3", "rel_gt_1e2", "tensors"):
        a[k] += b[k]
    a["max_abs"] = max(a["max_abs"], b["max_abs"]); a["max_rel"] = max(a["max_rel"], b["max_rel"])

def check_shard(args):
    src, dst, fn, stride = args
    t0 = time.time()
    stats = {}; problems = []; bf = {}
    with safe_open(f"{src}/{fn}", "pt") as fs:
        skeys = set(fs.keys())
        if not os.path.exists(f"{dst}/{fn}"):
            return dict(fn=fn, stats={}, bf={}, problems=[f"missing output shard {fn}"], secs=0)
        with safe_open(f"{dst}/{fn}", "pt") as fd:
            dkeys = set(fd.keys())
            quant = {k for k in skeys if not k.endswith("_scale") and k + "_scale" in skeys
                     and fs.get_slice(k).get_dtype() == "U8"}
            expected = set()
            for k in sorted(skeys):
                if k.endswith("_scale") and k[:-6] in quant:
                    expected.add(k); continue
                expected.add(k)
            extra = dkeys - expected
            if extra: problems.append(f"{len(extra)} unexpected keys in output, e.g. {sorted(extra)[:3]}")
            for k in sorted(skeys):
                if k not in dkeys:
                    problems.append(f"missing in output: {k}"); continue
                c = cls(k)
                if k in quant:
                    sp = fs.get_slice(k).get_shape(); ss = fs.get_slice(k + "_scale").get_shape()
                    dq = fd.get_slice(k); ds = fd.get_slice(k + "_scale")
                    want = sp[:-1] + [sp[-1] * 2]
                    if dq.get_shape() != want: problems.append(f"shape {k}: {dq.get_shape()} != {want}")
                    if ds.get_shape() != sp[:-1]: problems.append(f"scale shape {k}: {ds.get_shape()} != {sp[:-1]}")
                    if dq.get_dtype() not in ("F8_E4M3",): problems.append(f"dtype {k}: {dq.get_dtype()}")
                    if ds.get_dtype() != "F32": problems.append(f"scale dtype {k}: {ds.get_dtype()}")
                    if dq.get_shape() != want or ds.get_shape() != sp[:-1]: continue
                    st = stats.setdefault(c, new_stat()); st["tensors"] += 1
                    sps, sss, dqs, dss = fs.get_slice(k), fs.get_slice(k + "_scale"), dq, ds
                    E = sp[0]
                    for i in range(0, E, CH * stride):
                        j = min(E, i + CH)
                        p = sps[i:j]; sc = sss[i:j]
                        q = dqs[i:j]; rs = dss[i:j]
                        lo = BYTE_LUT[p.long()]                        # [e,r,c/2,2]
                        v = lo.reshape(*sc.shape, 32)
                        f = torch.pow(2.0, sc.float() - 127)
                        ref = (v * f[..., None]).reshape(*q.shape)
                        deq = q.float().reshape(*sc.shape, 32).reshape(*q.shape) * rs[..., None]
                        d = (deq - ref).abs()
                        nz = ref != 0
                        rel = d[nz] / ref[nz].abs()
                        st["n"] += ref.numel(); st["eq"] += int((deq == ref).sum())
                        st["max_abs"] = max(st["max_abs"], float(d.max()))
                        if rel.numel():
                            st["max_rel"] = max(st["max_rel"], float(rel.max()))
                            st["rel_gt_1e3"] += int((rel > 1e-3).sum()); st["rel_gt_1e2"] += int((rel > 1e-2).sum())
                        st["flushed"] += int(((deq == 0) & nz).sum()); st["spurious"] += int(((deq != 0) & ~nz).sum())
                        if not torch.isfinite(deq).all(): problems.append(f"non-finite in {k}")
                elif k.endswith("_scale") and k[:-6] in quant:
                    pass  # handled with its tensor
                else:
                    a = fs.get_tensor(k); b = fd.get_tensor(k)
                    ok = a.dtype == b.dtype and a.shape == b.shape and \
                        torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
                    s = bf.setdefault(f"{c} [{str(a.dtype).replace('torch.','')}]", [0, 0])
                    s[0] += 1; s[1] += int(ok)
                    if not ok: problems.append(f"NOT bit-identical: {k} ({a.dtype} {tuple(a.shape)} vs {b.dtype} {tuple(b.shape)})")
    return dict(fn=fn, stats=stats, bf=bf, problems=problems, secs=time.time() - t0)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--shards", default=""); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--expert-stride", type=int, default=1); ap.add_argument("--json", default="")
    a = ap.parse_args()
    files = sorted(os.path.basename(p) for p in glob.glob(f"{a.src}/model-*.safetensors"))
    if a.shards: files = [files[int(i)] for i in a.shards.split(",")]
    print(f"{len(files)} shards, workers={min(a.workers,2)}, stride={a.expert_stride}", flush=True)
    t0 = time.time(); tot = {}; bft = {}; probs = []
    with Pool(min(a.workers, 2)) as pool:
        for n, r in enumerate(pool.imap_unordered(check_shard, [(a.src, a.dst, f, a.expert_stride) for f in files]), 1):
            for c, s in r["stats"].items(): merge(tot.setdefault(c, new_stat()), s)
            for c, (n_, ok) in r["bf"].items():
                x = bft.setdefault(c, [0, 0]); x[0] += n_; x[1] += ok
            probs += r["problems"]
            print(f"[{n}/{len(files)}] {r['fn']} {r['secs']:.0f}s elapsed={time.time()-t0:.0f}s problems={len(r['problems'])}", flush=True)
    print("\n== MXFP4 -> FP8 (dequantized, per tensor class) ==")
    print(f"{'class':58s} {'tensors':>7s} {'values':>14s} {'exact_eq':>10s} {'max_abs':>10s} {'max_rel':>10s} {'flushed':>9s} {'rel>1e-3':>10s} {'rel>1e-2':>10s}")
    for c, s in sorted(tot.items()):
        print(f"{c:58s} {s['tensors']:7d} {s['n']:14d} {s['eq']/s['n']:10.6f} {s['max_abs']:10.3e} {s['max_rel']:10.3e} {s['flushed']:9d} {s['rel_gt_1e3']:10d} {s['rel_gt_1e2']:10d}")
    print("\n== Passthrough tensors, bit-identical (ok/total) ==")
    for c, (n_, ok) in sorted(bft.items()): print(f"{c:70s} {ok}/{n_}")
    print(f"\n== Structure/shape/bit-identity problems: {len(probs)} ==")
    for p in probs[:50]: print("  ", p)
    print(f"\nTOTAL wall time {time.time()-t0:.0f}s")
    if a.json: json.dump(dict(tot=tot, bf=bft, problems=probs), open(a.json, "w"), indent=1)
