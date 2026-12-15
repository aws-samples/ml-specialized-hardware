#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""Ergo FP8 -> per-rank weights (TPxDP, EP = TP*DP), CPU only, streaming.

  plan:     python ergo_rank_loader.py plan  --tp 16 --dp 4 [--layout compact|padded|dual]
  convert:  python ergo_rank_loader.py convert --tp 16 --dp 4 --tp-rank 0 --dp-rank 0 \
                [--threads 16] [--cold] [--layers 0-63] [--out DIR]

ep_rank = dp_rank*tp + tp_rank ; rank owns experts [ep_rank*E_L, (ep_rank+1)*E_L).
Layouts (per rank, checkpoint is out-major [out, in]):
  compact (tkg):  up [E_L,H,I] fp8 + scale [E_L,1,I] f32 ; down [E_L,I,H] fp8 + scale [E_L,H] f32
                  (cte compact [E_L,H,1,I]/[E_L,1,I] is a pure view of the same bytes)
  padded (current model.py bring-up): up [E_L,H,2,I] (gate half unused) + scale [E_L,2,I]
  dual: compact + separate cte copy (2x expert bytes)  [only for budgeting]
"""
import argparse, json, os, struct, sys, time
from concurrent.futures import ThreadPoolExecutor

import torch

CKPT = "/path/to/Ergo-fp8"
CFG = dict(H=8192, L=64, NH=64, NKV=8, HD=128, V=262144, E=256, I=4096, IS=8192,
           ID=32768, DENSE=1, EVERY=4, WIN=512)
DT = {"bf16": torch.bfloat16, "f32": torch.float32, "f8": torch.float8_e4m3fn}
NB = {"bf16": 2, "f32": 4, "f8": 1}
GiB = 1 << 30


def is_local(l): return (l + 1) % CFG["EVERY"] != 0


def deint_perm(hd):
    return torch.cat([torch.arange(0, hd, 2), torch.arange(1, hd, 2)])


# ----------------------------------------------------------------------------- plan
def rank_plan(tp, dp, tp_rank=0, dp_rank=0, layout="compact"):
    """[(name, shape, dtype_str)] held by this rank (analytic; asserted vs. loader in convert)."""
    c = CFG
    ep = tp * dp
    EL = c["E"] // ep
    H, I, IS, HD = c["H"], c["I"], c["IS"], c["HD"]
    qh = c["NH"] // tp
    kvh = 1 if tp >= c["NKV"] else c["NKV"] // tp
    out = []
    add = lambda n, s, d: out.append((n, tuple(s), d))
    add("embed_tokens", (c["V"] // tp, H), "bf16")      # vocab-sharded, ckpt is f32 -> bf16
    add("lm_head", (c["V"] // tp, H), "bf16")           # vocab(out)-sharded, out-major
    add("norm", (H,), "f32")
    for l in range(c["L"]):
        p = f"layers.{l}."
        add(p + "qkv", (H, (qh + 2 * kvh) * HD), "bf16")
        add(p + "o", (qh * HD, H), "bf16")
        add(p + "q_norm", (HD,), "f32"); add(p + "k_norm", (HD,), "f32")
        for n in ("attention_norm", "post_attention_norm", "ffn_norm", "post_ffn_norm",
                  "post_attention_residual", "post_ffn_residual"):
            add(p + n, (H,), "f32")
        if l < c["DENSE"]:
            add(p + "dense_up", (H, c["ID"] // tp), "bf16")
            add(p + "dense_down", (c["ID"] // tp, H), "bf16")
            continue
        add(p + "gate_kernel", (H, c["E"]), "bf16")
        add(p + "router_bias", (c["E"],), "f32")
        add(p + "shared_up", (H, IS // tp), "bf16")
        add(p + "shared_down", (IS // tp, H), "bf16")
        add(p + "shared_norm", (H,), "f32")
        add(p + "expert_norm", (EL, H), "f32")
        copies = 2 if layout == "dual" else 1
        for k in range(copies):
            sfx = "" if k == 0 else ".cte"
            if layout == "padded":
                add(p + "up" + sfx, (EL, H, 2, I), "f8"); add(p + "up_scale" + sfx, (EL, 2, I), "f32")
            else:
                add(p + "up" + sfx, (EL, H, I), "f8"); add(p + "up_scale" + sfx, (EL, 1, I), "f32")
            add(p + "down" + sfx, (EL, I, H), "f8"); add(p + "down_scale" + sfx, (EL, H), "f32")
    return out


def nbytes(shape, dt):
    n = 1
    for s in shape: n *= s
    return n * NB[dt]


def summarize(plan):
    cats = {"embed+lm_head": 0, "attention(qkv,o,qk_norm)": 0, "norms/residual": 0, "router": 0,
            "shared+dense mlp": 0, "expert weights fp8": 0, "expert scales+out_norm": 0}
    for n, s, d in plan:
        b = nbytes(s, d)
        t = n.replace(".cte", "").split(".")[-1]
        if n in ("embed_tokens", "lm_head"): k = "embed+lm_head"
        elif t in ("qkv", "o", "q_norm", "k_norm"): k = "attention(qkv,o,qk_norm)"
        elif t in ("gate_kernel", "router_bias"): k = "router"
        elif t in ("shared_up", "shared_down", "dense_up", "dense_down"): k = "shared+dense mlp"
        elif t in ("up", "down"): k = "expert weights fp8"
        elif t in ("up_scale", "down_scale", "expert_norm"): k = "expert scales+out_norm"
        else: k = "norms/residual"
        cats[k] += b
    return cats


def kv_per_rank(tp):
    kvh = 1 if tp >= CFG["NKV"] else CFG["NKV"] // tp
    per_tok_layer = 2 * kvh * CFG["HD"] * 2  # K+V bf16
    n_glob = sum(1 for l in range(CFG["L"]) if not is_local(l))
    return per_tok_layer, n_glob, CFG["L"] - n_glob


def cmd_plan(a):
    budget = 0.9 * 24 * GiB
    for tp, dp, layout in [(a.tp, a.dp, a.layout)] if not a.all else [
            (16, 4, "compact"), (16, 4, "padded"), (16, 4, "dual"),
            (8, 8, "compact"), (8, 8, "padded"), (8, 8, "dual")]:
        pl = rank_plan(tp, dp, 0, 0, layout)
        tot = sum(nbytes(s, d) for _, s, d in pl)
        print(f"== TP{tp} x DP{dp} EP{tp*dp} layout={layout}: {tot/GiB:.3f} GiB/rank, "
              f"remaining of {budget/GiB:.1f} GiB = {(budget-tot)/GiB:.3f} GiB")
        for k, v in summarize(pl).items():
            print(f"   {k:28s} {v/GiB:8.3f} GiB")
        if layout == "compact":
            ptl, ng, nl = kv_per_rank(tp)
            glob = ng * ptl  # bytes / token (all global layers)
            local = nl * CFG["WIN"] * ptl  # bytes / seq (all local layers, full window)
            print(f"   KV: global {glob} B/token/rank ({glob/1024:.1f} KiB), local {local/2**20:.1f} MiB/seq/rank")
            rem = budget - tot
            for reserve in (1.0, 1.5):
                kvb = rem - reserve * GiB
                if kvb <= 0: print(f"   reserve {reserve} GiB -> KV budget <= 0"); continue
                row = []
                for seqs in (1, 4, 8, 16, 32):
                    ctx = (kvb / seqs - local) / glob
                    row.append(f"{seqs}seq:{max(ctx,0)/1024:.0f}K")
                print(f"   reserve {reserve} GiB (acts/scratch/rt) -> KV {kvb/GiB:.2f} GiB; max ctx per seq per DP-replica: " + " ".join(row))


# ----------------------------------------------------------------------------- loader
def _hdr(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return 8 + n, json.loads(f.read(n))


_index = None
def index(ckpt=CKPT):
    global _index
    if _index is None:
        _index = json.load(open(f"{ckpt}/model.safetensors.index.json"))["weight_map"]
    return _index


class Shards:
    """per-thread cache of safe_open handles"""
    def __init__(self, ckpt):
        from safetensors import safe_open
        self.ckpt, self.so, self.h = ckpt, safe_open, {}
    def sl(self, name):
        fn = index(self.ckpt)[name]
        if fn not in self.h:
            self.h[fn] = self.so(f"{self.ckpt}/{fn}", framework="pt")
        return self.h[fn].get_slice(name)


def u8(t, fn):  # fp8-safe transform via uint8 view (fast, avoids fp8 kernels)
    return fn(t.view(torch.uint8)).view(torch.float8_e4m3fn)


def load_layer(ckpt, l, tp, dp, tp_rank, dp_rank, layout="compact"):
    c = CFG
    S = Shards(ckpt)
    ep = tp * dp
    EL = c["E"] // ep
    ep_rank = dp_rank * tp + tp_rank
    H, I, IS, HD = c["H"], c["I"], c["IS"], c["HD"]
    qh = c["NH"] // tp
    kvh = 1 if tp >= c["NKV"] else c["NKV"] // tp
    rep = tp // c["NKV"] if tp >= c["NKV"] else 1
    perm = deint_perm(HD)
    p = f"layers.{l}."
    o = {}
    # attention
    w = S.sl(p + "attention.wqkv.weight")
    q0 = tp_rank * qh * HD
    first = (tp_rank // rep) * kvh
    k0 = c["NH"] * HD + first * HD
    v0 = (c["NH"] + c["NKV"]) * HD + first * HD
    def ph(t):
        n = t.shape[0] // HD
        return t.reshape(n, HD, -1)[:, perm, :].reshape(n * HD, -1)
    q = w[q0:q0 + qh * HD]; k = w[k0:k0 + kvh * HD]; v = w[v0:v0 + kvh * HD]
    o[p + "qkv"] = torch.cat([ph(q), ph(k), v], 0).t().contiguous()
    wo = S.sl(p + "attention.wo.weight")
    o[p + "o"] = wo[:, q0:q0 + qh * HD].t().contiguous()
    for n in ("q_norm", "k_norm"):
        o[p + n] = S.sl(p + f"attention.{n}.weight")[:][perm].contiguous()
    for n in ("attention_norm", "post_attention_norm", "ffn_norm", "post_ffn_norm"):
        o[p + n] = S.sl(p + n + ".weight")[:]
    for n in ("post_attention_residual", "post_ffn_residual"):
        o[p + n] = S.sl(p + n + ".scale")[:]
    if l < c["DENSE"]:
        s = c["ID"] // tp
        o[p + "dense_up"] = S.sl(p + "feed_forward.up.weight")[tp_rank * s:(tp_rank + 1) * s].t().contiguous()
        o[p + "dense_down"] = S.sl(p + "feed_forward.down.weight")[:, tp_rank * s:(tp_rank + 1) * s].t().contiguous()
        return o
    ff = p + "feed_forward."
    o[p + "gate_kernel"] = S.sl(ff + "gate_kernel")[:]
    o[p + "router_bias"] = S.sl(ff + "router_bias")[:]
    s = IS // tp
    # ckpt shared_up/down are stored [in,out] (model.py is_storage_transposed=False)
    o[p + "shared_up"] = S.sl(ff + "shared_up_proj")[:, tp_rank * s:(tp_rank + 1) * s].contiguous()
    o[p + "shared_down"] = S.sl(ff + "shared_down_proj")[tp_rank * s:(tp_rank + 1) * s].contiguous()
    o[p + "shared_norm"] = S.sl(ff + "shared_expert_output_norm.scale")[:]
    e0, e1 = ep_rank * EL, (ep_rank + 1) * EL
    o[p + "expert_norm"] = S.sl(ff + "expert_output_norm.scale")[e0:e1]
    up = S.sl(ff + "up_proj")[e0:e1]                       # [EL, I, H] fp8
    ups = S.sl(ff + "up_proj_scale")[e0:e1].float()        # [EL, I]
    if layout == "padded":
        t = torch.zeros(EL, H, 2, I, dtype=torch.uint8)
        t[:, :, 1, :] = up.view(torch.uint8).transpose(1, 2)
        o[p + "up"] = t.view(torch.float8_e4m3fn)
        sc = torch.ones(EL, 2, I); sc[:, 1, :] = ups; o[p + "up_scale"] = sc
    else:
        o[p + "up"] = u8(up, lambda x: x.transpose(1, 2).contiguous())   # [EL, H, I]
        o[p + "up_scale"] = ups.reshape(EL, 1, I).contiguous()
    o[p + "down"] = u8(S.sl(ff + "down_proj")[e0:e1], lambda x: x.transpose(1, 2).contiguous())  # [EL, I, H]
    o[p + "down_scale"] = S.sl(ff + "down_proj_scale")[e0:e1].float()
    return o


def load_globals(ckpt, tp, tp_rank):
    S = Shards(ckpt)
    s = CFG["V"] // tp
    o = {}
    o["embed_tokens"] = S.sl("tok_embeddings.weight")[tp_rank * s:(tp_rank + 1) * s].to(torch.bfloat16)
    o["lm_head"] = S.sl("output.weight")[tp_rank * s:(tp_rank + 1) * s].contiguous()
    o["norm"] = S.sl("norm.weight")[:]
    return o


def evict(ckpt, names):
    """drop page cache for the byte spans of these tensors (cold-read timing)"""
    idx = index(ckpt)
    hd = {}
    for n in names:
        fn = idx[n]
        if fn not in hd: hd[fn] = _hdr(f"{ckpt}/{fn}")
        base, h = hd[fn]
        a, b = h[n]["data_offsets"]
        fd = os.open(f"{ckpt}/{fn}", os.O_RDONLY)
        os.posix_fadvise(fd, base + a, b - a, os.POSIX_FADV_DONTNEED)
        os.close(fd)


def layer_src_names(l):
    p = f"layers.{l}."
    n = [p + "attention.wqkv.weight", p + "attention.wo.weight"]
    if l < CFG["DENSE"]:
        return n + [p + "feed_forward.up.weight", p + "feed_forward.down.weight"]
    ff = p + "feed_forward."
    return n + [ff + x for x in ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale",
                                 "shared_up_proj", "shared_down_proj")]


def convert_rank(tp, dp, tp_rank, dp_rank, layers=range(64), threads=16, ckpt=CKPT, layout="compact", cold=False):
    if cold:
        t = time.time()
        names = [n for l in layers for n in layer_src_names(l)] + ["tok_embeddings.weight", "output.weight"]
        evict(ckpt, names)
        print(f"evicted page cache for {len(names)} tensors in {time.time()-t:.1f}s", flush=True)
    t0 = time.time()
    out = load_globals(ckpt, tp, tp_rank)
    with ThreadPoolExecutor(threads) as ex:
        for d in ex.map(lambda l: load_layer(ckpt, l, tp, dp, tp_rank, dp_rank, layout), layers):
            out.update(d)
    return out, time.time() - t0


def cmd_convert(a):
    lo, hi = (a.layers.split("-") + [None])[:2]
    layers = range(int(lo), int(hi or lo) + 1)
    out, dt = convert_rank(a.tp, a.dp, a.tp_rank, a.dp_rank, layers, a.threads, a.ckpt, a.layout, a.cold)
    tot = sum(t.numel() * t.element_size() for t in out.values())
    print(f"converted tp{a.tp}xdp{a.dp} rank(tp={a.tp_rank},dp={a.dp_rank}) layers {layers.start}-{layers.stop-1} "
          f"threads={a.threads} cold={a.cold}: {tot/GiB:.3f} GiB in {dt:.1f}s = {tot/GiB/dt:.2f} GiB/s")
    if len(layers) == 64:  # verify against analytic plan
        pl = {n: (s, d) for n, s, d in rank_plan(a.tp, a.dp, a.tp_rank, a.dp_rank, a.layout)}
        bad = [n for n, t in out.items() if n not in pl or tuple(t.shape) != pl[n][0] or t.dtype != DT[pl[n][1]]]
        print("plan check:", "OK" if not bad and len(out) == len(pl) else f"MISMATCH {bad[:5]} ({len(out)} vs {len(pl)})")
    if a.out:
        from safetensors.torch import save_file
        os.makedirs(a.out, exist_ok=True)
        t = time.time()
        save_file(out, f"{a.out}/rank_tp{a.tp_rank}_dp{a.dp_rank}.safetensors")
        print(f"saved in {time.time()-t:.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "convert"])
    ap.add_argument("--tp", type=int, default=16); ap.add_argument("--dp", type=int, default=4)
    ap.add_argument("--tp-rank", type=int, default=0); ap.add_argument("--dp-rank", type=int, default=0)
    ap.add_argument("--layout", default="compact"); ap.add_argument("--all", action="store_true")
    ap.add_argument("--threads", type=int, default=16); ap.add_argument("--cold", action="store_true")
    ap.add_argument("--layers", default="0-63"); ap.add_argument("--out", default=None)
    ap.add_argument("--ckpt", default=CKPT)
    a = ap.parse_args()
    {"plan": cmd_plan, "convert": cmd_convert}[a.cmd](a)
