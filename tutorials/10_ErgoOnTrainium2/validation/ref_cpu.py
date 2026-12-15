# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""Independent CPU fp32 reference of Ergo (FP8 ckpt dequantized) for the first N layers.
Usage: python ref_cpu.py CKPT_DIR NLAYERS OUT.pt
Dumps per-layer fp32 residual and last-position logprobs after each depth k (norm+lm_head)."""
import json, sys, math, torch
import torch.nn.functional as F
from safetensors import safe_open

CK, N, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
TOKENS = [2, 1051, 3874, 5012, 220, 9021, 17, 4410, 872, 31337, 6, 12000]
NLAST = 0
if len(sys.argv) > 4:
    TOKENS = json.load(open(sys.argv[4])); NLAST = int(sys.argv[5])
H, NQ, NKV, D, E, K, EPS = 8192, 64, 8, 128, 256, 8, 1e-12
SCALE = 2.8284271247461903
torch.set_num_threads(64)
idx = json.load(open(f"{CK}/model.safetensors.index.json"))["weight_map"]
_open = {}


def sf(name):
    f = idx[name]
    if f not in _open:
        _open[f] = safe_open(f"{CK}/{f}", "pt")
    return _open[f]


def W(name):
    return sf(name).get_tensor(name)


def rms(x, w=None, eps=EPS):
    y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
    return y if w is None else y * w.float()


def bf(x):
    return x.to(torch.bfloat16).float()


def relu2(x):
    return F.relu(x).square()


def lin(x, w):  # w [out,in]
    return bf(x) @ w.float().t()


T = len(TOKENS)
pos = torch.arange(T)
inv = 1e6 ** (-torch.arange(0, D, 2).float() / D)
ang = pos[:, None].float() * inv[None]
cos, sin = ang.cos(), ang.sin()


import os
HYP = os.environ.get("REF_HYP")
if HYP == "restartpos":
    _p = torch.cat([torch.arange(min(128, T)), torch.arange(max(T - 128, 0))])
    _ang = _p[:, None].float() * inv[None]
    cos, sin = _ang.cos(), _ang.sin()
def rope(x):  # x [T,h,D] interleaved pairs
    x0, x1 = x[..., 0::2], x[..., 1::2]
    c, s = cos[:, None], sin[:, None]
    out = torch.empty_like(x)
    out[..., 0::2] = x0 * c - x1 * s
    out[..., 1::2] = x0 * s + x1 * c
    return out


def coefs(scale):
    s = scale.float()
    sg = torch.sigmoid(s)
    return sg, torch.sqrt(1 - sg * sg)


def attention(l, x, local):
    p = f"layers.{l}.attention."
    qkv = lin(x, W(p + "wqkv.weight"))
    q = qkv[:, : NQ * D].view(T, NQ, D)
    k = qkv[:, NQ * D : (NQ + NKV) * D].view(T, NKV, D)
    v = qkv[:, (NQ + NKV) * D :].view(T, NKV, D)
    q = rms(q, W(p + "q_norm.weight"))
    k = rms(k, W(p + "k_norm.weight"))
    if local:
        q, k = rope(q), rope(k)
    k = k.repeat_interleave(NQ // NKV, dim=1)
    v = v.repeat_interleave(NQ // NKV, dim=1)
    sc = torch.einsum("thd,shd->hts", q, k) / math.sqrt(D)
    i = torch.arange(T)
    mask = (i[None, :] <= i[:, None]) & (i[:, None] - i[None, :] < 512) if local else (i[None, :] <= i[:, None])
    if HYP == "noprior":
        mask = mask & ~((i[:, None] >= 128) & (i[None, :] < 128))
    sc = sc.masked_fill(~mask[None], float("-inf"))
    o = torch.einsum("hts,shd->thd", sc.softmax(-1), v).reshape(T, NQ * D)
    return lin(o, W(p + "wo.weight"))


def dense(l, x):
    p = f"layers.{l}.feed_forward."
    return lin(relu2(lin(x, W(p + "up.weight"))), W(p + "down.weight"))


def moe(l, x):
    p = f"layers.{l}.feed_forward."
    logits = bf(x) @ W(p + "gate_kernel").float()
    sc = torch.sigmoid(logits)
    sel = (sc + W(p + "router_bias").float()).topk(K, dim=-1).indices
    w = sc.gather(1, sel)
    w = w / w.sum(-1, keepdim=True) * SCALE
    nsc = W(p + "expert_output_norm.scale").float()
    up_s = sf(p + "up_proj").get_slice(p + "up_proj")
    dn_s = sf(p + "down_proj").get_slice(p + "down_proj")
    ups, dns = W(p + "up_proj_scale"), W(p + "down_proj_scale")
    out = torch.zeros(T, H)
    cache = {}
    for t in range(T):
        for j in range(K):
            e = int(sel[t, j])
            if e not in cache:
                u = up_s[e : e + 1][0].float() * ups[e][:, None]
                d = dn_s[e : e + 1][0].float() * dns[e][:, None]
                cache[e] = (u, d)
            u, d = cache[e]
            y = relu2(bf(x[t]) @ u.t())
            y = bf(y) @ d.t()
            out[t] += w[t, j] * rms(y, nsc[e])
    sh_in = W(p + "shared_up_proj").float()  # [in,out]
    sh = relu2(bf(x) @ sh_in)
    sh = bf(sh) @ W(p + "shared_down_proj").float()
    return out, sh, W(p + "shared_expert_output_norm.scale").float()


res = bf(W("tok_embeddings.weight")[TOKENS]).float()
x = bf(rms(res, W("layers.0.attention_norm.weight")))
dump = {"tokens": TOKENS, "residuals": [], "logprobs": {}}
def lp(r):
    return (bf(rms(r[-1:], W("norm.weight"))) @ W("output.weight").float().t())[0].log_softmax(-1)
dump["logprobs"]["embed"] = lp(res)
for l in range(N):
    local = (l + 1) % 4 != 0
    a = attention(l, x, local)
    if l == 0: dump["logprobs"]["a0raw"] = (bf(a[-1:]) @ W("output.weight").float().t())[0].log_softmax(-1)
    b = rms(a, W(f"layers.{l}.post_attention_norm.weight"))
    bc, rc = coefs(W(f"layers.{l}.post_attention_residual.scale"))
    res = bc * b + rc * res
    if l == 0: dump["logprobs"]["attn0"] = lp(res)
    xf = bf(rms(res, W(f"layers.{l}.ffn_norm.weight")))
    if l == 0:
        f = dense(l, xf)
    else:
        f, sh, ssc = moe(l, xf)
        s = bf(rms(sh) * ssc)
        f = bf(f + s)
    b = rms(f, W(f"layers.{l}.post_ffn_norm.weight"))
    bc, rc = coefs(W(f"layers.{l}.post_ffn_residual.scale"))
    res = bc * b + rc * res
    nxt = W(f"layers.{l+1}.attention_norm.weight") if l + 1 < N else W("norm.weight")
    x = bf(rms(res, nxt))
    dump["residuals"].append(res.clone())
    print("layer", l, "res rms", res.pow(2).mean().sqrt().item(), flush=True)
    # logits after depth l+1
    fin = bf(rms(res[-1:], W("norm.weight")))
    lg = (fin @ W("output.weight").float().t())[0]
    dump["logprobs"][l + 1] = lg.log_softmax(-1)
    top = dump["logprobs"][l + 1].topk(5)
    print("  depth", l + 1, "top5", top.indices.tolist(), [round(v, 3) for v in top.values.tolist()], flush=True)
if NLAST:
    fin = bf(rms(res[-NLAST:], W("norm.weight")))
    dump["last"] = (fin @ W("output.weight").float().t()).log_softmax(-1)
torch.save(dump, OUT)
