# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# DECODE golden: 600-token prefill + 8 greedy steps through layers 0-3. Usage: EMU=0|1 decode.py OUTDIR
import sys, os, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import golden as G
from golden import *
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); NLAY = 4
Wl = W("output.weight"); fnw = W("norm.weight")
emb = sf("tok_embeddings.weight").get_slice("tok_embeddings.weight")
def fwd(ids, pos0):
    res = torch.cat([emb[i:i + 1] for i in ids.tolist()]).float()
    x = rb(rms(res, W("layers.0.attention_norm.weight")))
    for l in range(NLAY):
        p = f"layers.{l}."; S = {}
        a = attention(l, x, S, p, pos0)
        res, fi = resid_norm(a, res, W(p + "post_attention_norm.weight"), W(p + "post_attention_residual.scale"), W(p + "ffn_norm.weight"), S, "a")
        if is_moe(l): ff = moe(l, fi, S, p)
        else:
            f = p + "feed_forward."; ff = rb(rb(relu2(rb(fi @ W(f + "up.weight").T))) @ W(f + "down.weight").T)
        nw = W(f"layers.{l+1}.attention_norm.weight") if l + 1 < NLAY else fnw
        res, x = resid_norm(ff, res, W(p + "post_ffn_norm.weight"), W(p + "post_ffn_residual.scale"), nw, S, "f")
    return x[-1] @ Wl.T, res[-1]
g = torch.Generator().manual_seed(1)
prompt = torch.randint(0, cfg["vocab_size"], (600,), generator=g)
def run(window, forced=None):
    G.WINDOW = window; G.CACHE = {}; t0 = time.time(); steps = []
    lg, r = fwd(prompt, 0); toks = []
    for s in range(9):
        t5 = lg.topk(5); nxt = int(lg.argmax()) if forced is None else int(forced[s])
        steps.append({"logits": lg, "top5_ids": t5.indices, "top5_vals": t5.values, "last_resid": r, "argmax": int(lg.argmax()), "fed": nxt, "finite": bool(torch.isfinite(lg).all())})
        print(f"win={window} step{s} top5={t5.indices.tolist()} {[round(v,3) for v in t5.values.tolist()]} t={time.time()-t0:.0f}s", flush=True)
        if s == 8: break
        toks.append(nxt); lg, r = fwd(torch.tensor([nxt]), 600 + s)
    return steps
a = run(512); forced = [s["fed"] for s in a]
b = run(10 ** 9, forced)
cmp = [{"step": i, "max_abs_logit_diff": float((x["logits"] - y["logits"]).abs().max()), "argmax_same": x["argmax"] == y["argmax"]} for i, (x, y) in enumerate(zip(a, b))]
for c in cmp: print(c)
torch.save({"prompt": prompt, "window512": a, "window_disabled_teacher_forced": b, "compare": cmp,
            "note": "step 0 = prefill last-token (pos 599); step s>0 = decode of token fed at pos 599+s; 'fed' is greedy token (window512 argmax) appended after each step; steps 0..8 (8 decode steps + prefill)"}, OUT + "/decode.pt")
