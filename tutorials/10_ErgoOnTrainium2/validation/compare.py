# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
import sys, torch
ref = torch.load("./ref4.pt")
for k in map(int, sys.argv[1:]):
    try: n = torch.load(f"./neu{k}.pt")
    except Exception as e: print(k, "missing", e); continue
    n = n.float().log_softmax(-1); r = ref["logprobs"][k]
    top = r.topk(20).indices
    d = (n[top]-r[top]).abs()
    print(f"depth {k}: top1 ref={r.argmax().item()} neu={n.argmax().item()} | top20 |dlogp| max={d.max():.4f} mean={d.mean():.4f} | top20 overlap={len(set(top.tolist())&set(n.topk(20).indices.tolist()))}/20 | KL(ref||neu)={(r.exp()*(r-n)).sum():.5f}")
