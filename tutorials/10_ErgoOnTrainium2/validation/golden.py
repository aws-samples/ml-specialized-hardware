# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# Standalone fp32 reference of first 4 Ergo layers. Usage: golden.py OUTDIR [emu]
import sys, os, json, time, math, torch
import torch.nn.functional as F
from safetensors import safe_open
OUT = sys.argv[1] if __name__=="__main__" else None; EMU = os.environ.get("EMU","0")=="1" or (__name__=="__main__" and len(sys.argv) > 2 and sys.argv[2] == "emu")
torch.set_num_threads(96); torch.set_grad_enabled(False)
CK = "/path/to/Ergo/"; cfg = json.load(open(CK + "config.json"))
H = cfg["hidden_size"]; EPS = cfg["rms_norm_eps"]; HD = cfg["head_dim"]; NQ = cfg["num_attention_heads"]; NKV = cfg["num_key_value_heads"]
TOPK = cfg["num_experts_per_tok"]; RSF = cfg["moe_routed_scaling_factor"]; WIN = cfg["local_attention_window"]; NL = 8; WINDOW = WIN; CACHE = None
idx = json.load(open(CK + "model.safetensors.index.json"))["weight_map"]
_h = {}
def sf(name):
    f = idx[name]
    if f not in _h: _h[f] = safe_open(CK + f, "pt")
    return _h[f]
def W(name): return sf(name).get_tensor(name).float()
def rb(x): return x.bfloat16().float() if EMU else x
def rms(x, w): return x / torch.sqrt(x.square().mean(-1, keepdim=True) + EPS) * w
def relu2(x): return F.relu(x).square()
def is_local(l): return (l + 1) % cfg["global_attention_every_n_layers"] != 0
def is_moe(l): return l >= cfg["num_dense_blocks"]
FP4 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
def dequant(name, e):
    p = sf(name).get_slice(name)[e:e + 1][0]            # [out, in/2] uint8
    s = sf(name + "_scale").get_slice(name + "_scale")[e:e + 1][0]  # [out, in/32] uint8
    lo, hi = FP4[(p & 15).long()], FP4[(p >> 4).long()]
    w = torch.stack([lo, hi], -1).reshape(p.shape[0], -1)          # low nibble first
    sc = torch.exp2(s.float() - 127.0)                              # UE8M0
    return (w.view(p.shape[0], -1, 32) * sc[..., None]).reshape(p.shape[0], -1)
def rope_cs(T, pos0=0):
    inv = 1.0 / (cfg["rope_theta"] ** (torch.arange(0, HD, 2).float() / HD))
    a = (pos0 + torch.arange(T)).float()[:, None] * inv[None]
    return a.cos(), a.sin()
def resid_coefs(scale):
    sg = torch.sigmoid(scale)
    rc = torch.where(scale < 1.0, torch.sqrt(1.0 - sg * sg), sg * torch.sqrt(2.0 * torch.exp(-scale) + torch.exp(-2.0 * scale)))
    return sg, rc

def attention(l, x, S, p, pos0=0):
    T = x.shape[0]
    qkv = rb(x @ W(p + "attention.wqkv.weight").T); S["qkv"] = qkv
    q, k, v = qkv.split([NQ * HD, NKV * HD, NKV * HD], -1)
    q = rb(rms(q.reshape(T, NQ, HD), W(p + "attention.q_norm.weight"))); k = rb(rms(k.reshape(T, NKV, HD), W(p + "attention.k_norm.weight")))
    S["q_normed"], S["k_normed"] = q.clone(), k.clone()
    if is_local(l):
        c, s = rope_cs(T, pos0); c, s = c[:, None], s[:, None]
        def rot(t):
            a, b = t[..., 0::2], t[..., 1::2]
            return torch.stack([a * c - b * s, b * c + a * s], -1).reshape(t.shape)
        q, k = rb(rot(q)), rb(rot(k))
    S["q_final"], S["k_final"] = q.clone(), k.clone(); S["v"] = v.reshape(T, NKV, HD).clone()
    v = v.reshape(T, NKV, HD)
    if CACHE is not None:
        if l in CACHE: k = torch.cat([CACHE[l][0], k]); v = torch.cat([CACHE[l][1], v])
        CACHE[l] = (k, v)
    Tk = k.shape[0]
    kk = k.repeat_interleave(NQ // NKV, 1); vv = v.repeat_interleave(NQ // NKV, 1)
    sc = torch.einsum("qhd,khd->hqk", q, kk) * HD ** -0.5
    i = (pos0 + torch.arange(T))[:, None]; j = torch.arange(Tk)[None]
    m = j <= i
    if is_local(l): m &= (i - j) < WINDOW
    sc = sc.masked_fill(~m, float("-inf")); pr = sc.softmax(-1)
    o = rb(torch.einsum("hqk,khd->qhd", pr, vv).reshape(T, NQ * HD)); S["attn_out"] = o
    out = rb(o @ W(p + "attention.wo.weight").T); S["o_proj_out"] = out
    return out

def resid_norm(branch, residual, post_w, rs, next_w, S, tag):
    # branch already holds bf16 rounding in EMU mode
    bn = rms(branch, post_w); sg, rc = resid_coefs(rs)
    res = sg * bn + rc * residual
    S[tag + "_branch_normed"] = bn; S[tag + "_residual"] = res
    nxt = rb(rms(res, next_w)); S[tag + "_next_norm_out"] = nxt
    return res, nxt

def moe(l, x, S, p):
    T = x.shape[0]; f = p + "feed_forward."
    logits = rb(x) @ rb(W(f + "gate_kernel"))          # [T,E]
    bias = W(f + "router_bias"); sc = torch.sigmoid(logits)
    top = torch.topk(sc + bias, TOPK, dim=-1).indices
    wt = sc.gather(1, top); wt = wt / wt.sum(-1, keepdim=True) * RSF
    S["router_logits"], S["router_scores"] = logits, sc
    S["topk_ids"], S["topk_weights"] = top, wt
    raw = torch.zeros(T, TOPK, H)
    for e in top.unique().tolist():
        t, kk = (top == e).nonzero(as_tuple=True)
        wu = dequant(f + "up_proj", e); wd = dequant(f + "down_proj", e)
        h = rb(relu2(rb(x[t] @ wu.T))); raw[t, kk] = rb(h @ wd.T)
    ns = W(f + "expert_output_norm.scale")                                               # [E,H]
    normed = rb(rms(raw, ns[top]))
    S["expert_out_raw"], S["expert_out_normed"] = raw, normed
    routed = rb((normed * wt[..., None]).sum(1)); S["routed_sum"] = routed
    su = rb(x @ W(f + "shared_up_proj")); sh = rb(rb(relu2(su)) @ W(f + "shared_down_proj"))   # [in,out] storage
    S["shared_out_raw"] = sh
    shn = rb(rms(sh, W(f + "shared_expert_output_norm.scale"))); S["shared_out_normed"] = shn
    return rb(routed + shn)

def run(ids, d, nl=None):
    os.makedirs(d, exist_ok=True); T = len(ids); t0 = time.time(); log = []
    emb = sf("tok_embeddings.weight").get_slice("tok_embeddings.weight"); E = torch.cat([emb[i:i + 1] for i in ids.tolist()]).float()
    torch.save({"input_ids": ids, "embedding_out": E}, d + "/embed.pt")
    res = E; S0 = {}; depth = {}; lm = sf("output.weight"); Wl = lm.get_tensor("output.weight").float(); fnw = W("norm.weight")
    x = rb(rms(res, W("layers.0.attention_norm.weight"))); torch.save({"attn_input_norm_L0": x}, d + "/L0_attn_in.pt")
    for l in range(NL):
        S = {}; p = f"layers.{l}."; S["attn_input_norm"] = x
        a = attention(l, x, S, p)
        res, ffn_in = resid_norm(a, res, W(p + "post_attention_norm.weight"), W(p + "post_attention_residual.scale"), W(p + "ffn_norm.weight"), S, "post_attn")
        S["ffn_input_norm"] = ffn_in
        if is_moe(l): ff = moe(l, ffn_in, S, p)
        else:
            f = p + "feed_forward."; up = rb(ffn_in @ W(f + "up.weight").T); S["dense_up"] = up
            ff = rb(rb(relu2(up)) @ W(f + "down.weight").T)
        S["ffn_out"] = ff
        nxt_w = W(f"layers.{l+1}.attention_norm.weight") if l + 1 < NL else W("norm.weight")
        res, x = resid_norm(ff, res, W(p + "post_ffn_norm.weight"), W(p + "post_ffn_residual.scale"), nxt_w, S, "post_ffn")
        S["layer_out_residual"] = res
        bad = [k for k, v in S.items() if v.is_floating_point() and not torch.isfinite(v).all()]
        msg = f"L{l} t={time.time()-t0:.0f}s resid absmax={res.abs().max():.3f} rms={res.square().mean().sqrt():.3f} nonfinite={bad}"; print(msg, flush=True); log.append(msg)
        torch.save(S, f"{d}/layer{l}.pt")
        fx = rb(rms(res, fnw)); lg = fx @ Wl.T; t5 = lg[-1].topk(5)
        depth[l + 1] = {"final_norm_out": fx, "logits": lg, "last_top5_ids": t5.indices, "last_top5_vals": t5.values}
        log.append(f"depth {l+1}: top5 {t5.indices.tolist()} {[round(v,3) for v in t5.values.tolist()]}")
    xn = x  # = bf16-ish final norm(residual) * norm.weight
    torch.save(depth, d + "/depth_logits.pt")
    logits = xn @ Wl.T; top5 = logits[-1].topk(5)
    torch.save({"final_norm_out": xn, "logits": logits, "last_top5_ids": top5.indices, "last_top5_vals": top5.values}, d + "/final.pt")
    msg = f"final logits finite={torch.isfinite(logits).all().item()} last-token top5 ids={top5.indices.tolist()} vals={[round(v,3) for v in top5.values.tolist()]} total={time.time()-t0:.0f}s"
    print(msg, flush=True); log.append(msg); open(d + "/log.txt", "w").write("\n".join(log))

if __name__ == "__main__":
  A = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8])
  g = torch.Generator().manual_seed(0); B = torch.randint(0, cfg["vocab_size"], (40,), generator=g)
  for name, ids in (("promptA", A), ("promptB", B)): run(ids, f"{OUT}/{name}")
