# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# Full 64-layer CPU golden. Usage: EMU=0|1 full64.py OUTROOT   (resumable; checkpoint per layer / per decode step)
import sys, os, time, json, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import golden as G
from golden import *
ROOT = sys.argv[1]; NLAY = 64; DEPTHS = (8, 16, 24, 32, 48, 64); NGEN = 8
LOG = open(os.environ.get("LOGF", "full64.log"), "a")
def log(m):
    m = f"[{'emu' if G.EMU else 'fp32'}] {m}"; print(m, flush=True); LOG.write(m + "\n"); LOG.flush()
Wl = W("output.weight"); fnw = W("norm.weight")
emb = sf("tok_embeddings.weight").get_slice("tok_embeddings.weight")
def save(obj, path):
    torch.save(obj, path + ".tmp"); os.replace(path + ".tmp", path)
def layer_fwd(l, res, x, pos0):
    p = f"layers.{l}."; S = {}
    a = attention(l, x, S, p, pos0)
    res, fi = resid_norm(a, res, W(p + "post_attention_norm.weight"), W(p + "post_attention_residual.scale"), W(p + "ffn_norm.weight"), S, "a")
    if is_moe(l): ff = moe(l, fi, S, p)
    else:
        f = p + "feed_forward."; ff = rb(rb(relu2(rb(fi @ W(f + "up.weight").T))) @ W(f + "down.weight").T)
    nw = W(f"layers.{l+1}.attention_norm.weight") if l + 1 < NLAY else fnw
    res, x = resid_norm(ff, res, W(p + "post_ffn_norm.weight"), W(p + "post_ffn_residual.scale"), nw, S, "f")
    ok = bool(torch.isfinite(res).all())
    return res, x, ok, (S["topk_ids"][-1].tolist() if "topk_ids" in S else None)
def head(res_last):
    fx = rb(rms(res_last, fnw)); lg = fx @ Wl.T; t5 = lg.topk(5)
    return lg, t5
def prompt_run(name, ids, with_cache):
    d = f"{ROOT}/{name}"; os.makedirs(d + "/layers", exist_ok=True)
    stp = d + "/state.pt"; t0 = time.time()
    if os.path.exists(stp):
        st = torch.load(stp); log(f"{name}: resume at layer {st['next']}")
    else:
        E = torch.cat([emb[i:i + 1] for i in ids.tolist()]).float()
        res = E; x = rb(rms(res, W("layers.0.attention_norm.weight")))
        st = {"next": 0, "res": res, "x": x, "cache": {}, "depth": {}, "stats": []}
    G.CACHE = st["cache"] if with_cache else None
    for l in range(st["next"], NLAY):
        tl = time.time()
        res, x, ok, route = layer_fwd(l, st["res"], st["x"], 0)
        st["res"], st["x"] = res, x
        stat = {"layer": l, "absmax": float(res.abs().max()), "rms": float(res.square().mean().sqrt()), "finite": ok, "last_tok_experts": route, "sec": time.time() - tl}
        st["stats"].append(stat)
        save({"layer_out_residual_last": res[-1].clone(), "next_norm_out_last": x[-1].clone()}, f"{d}/layers/layer{l:02d}.pt")
        if l + 1 in DEPTHS:
            lg, t5 = head(res[-1]); st["depth"][l + 1] = {"logits_last": lg, "top5_ids": t5.indices, "top5_vals": t5.values}
            save(st["depth"], d + "/depth_logits.pt")
            log(f"{name}: depth {l+1} top5 {t5.indices.tolist()} {[round(v,3) for v in t5.values.tolist()]}")
        st["next"] = l + 1
        save(st, stp)
        log(f"{name} L{l} absmax={stat['absmax']:.1f} rms={stat['rms']:.2f} finite={ok} {stat['sec']:.1f}s total={time.time()-t0:.0f}s")
    lg, t5 = head(st["res"][-1])
    save({"top5_ids": t5.indices, "top5_vals": t5.values, "logits_last": lg, "stats": st["stats"], "input_ids": ids}, d + "/final.pt")
    log(f"{name}: FINAL top5 {t5.indices.tolist()} {[round(v,3) for v in t5.values.tolist()]}")
    return st, lg
def decode(st, lg0, d):
    G.CACHE = st["cache"]; T0 = 8; dp = d + "/decode_state.pt"
    ds = torch.load(dp) if os.path.exists(dp) else {"toks": [], "steps": [{"top5_ids": lg0.topk(5).indices, "top5_vals": lg0.topk(5).values, "logits": lg0, "kind": "prefill"}], "cache": st["cache"], "sec": []}
    if ds["cache"] is not st["cache"]: G.CACHE = ds["cache"]
    while len(ds["toks"]) < NGEN:
        t0 = time.time(); s = len(ds["toks"]); nxt = int(ds["steps"][-1]["logits"].argmax()); ds["toks"].append(nxt)
        pos = T0 + s; res = emb[nxt:nxt + 1].float(); x = rb(rms(res, W("layers.0.attention_norm.weight")))
        for l in range(NLAY): res, x, ok, _ = layer_fwd(l, res, x, pos)
        lg, t5 = head(res[-1])
        ds["steps"].append({"top5_ids": t5.indices, "top5_vals": t5.values, "logits": lg, "kind": f"decode_pos{pos}", "finite": ok}); ds["sec"].append(time.time() - t0)
        save(ds, dp); log(f"decode step {s}: fed {nxt} -> top5 {t5.indices.tolist()} {[round(v,3) for v in t5.values.tolist()]} {ds['sec'][-1]:.0f}s")
    gen = ds["toks"]; save({"generated_ids": gen, "steps": ds["steps"], "sec_per_token": ds["sec"], "note": "toks[i] = argmax of steps[i]; steps[0]=prefill last token"}, d + "/decode.pt")
    log(f"generated {gen}; sec/token {sum(ds['sec'])/len(ds['sec']):.0f}")
A = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8])
B = torch.randint(0, cfg["vocab_size"], (40,), generator=torch.Generator().manual_seed(0))
stA, lgA = prompt_run("promptA", A, True)
prompt_run("promptB", B, False)
decode(stA, lgA, ROOT + "/promptA")
log("DONE")
