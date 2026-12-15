# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
import json, time, threading, urllib.request, random, sys
random.seed(2)
def one(n_prompt, n_out, res, idx):
    ids = [random.randint(1000, 200000) for _ in range(n_prompt)]
    body = {"model": "ergo-1", "prompt": ids, "max_tokens": n_out, "temperature": 0, "stream": True, "ignore_eos": True}
    req = urllib.request.Request("http://127.0.0.1:8000/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); ts = []
    with urllib.request.urlopen(req, timeout=7200) as r:
        for line in r:
            if line.startswith(b"data:") and b"[DONE]" not in line: ts.append(time.time())
    res[idx] = (t0, ts)
def run(conc, n_prompt, n_out):
    res = [None] * conc
    th = [threading.Thread(target=one, args=(n_prompt, n_out, res, i)) for i in range(conc)]
    t0 = time.time(); [t.start() for t in th]; [t.join() for t in th]
    # steady-state window: from when the last request got its first token to when the first request finishes
    start = max(r[1][0] for r in res); end = min(r[1][-1] for r in res)
    toks = sum(sum(1 for t in r[1] if start <= t <= end) for r in res)
    steady = toks / (end - start) if end > start else float("nan")
    ttft = sorted(r[1][0] - r[0] for r in res)
    tpot = [(r[1][-1] - r[1][0]) / (len(r[1]) - 1) * 1000 for r in res]
    print(f"conc={conc:3d} prompt={n_prompt} out={n_out}: steady agg {steady:6.1f} tok/s | per-stream TPOT ms min/med/max {min(tpot):.0f}/{sorted(tpot)[len(tpot)//2]:.0f}/{max(tpot):.0f} | TTFT s min/max {ttft[0]:.1f}/{ttft[-1]:.1f} | wall {time.time()-t0:.0f}s", flush=True)
n_prompt = int(sys.argv[1]) if len(sys.argv) > 1 else 500
n_out = int(sys.argv[2]) if len(sys.argv) > 2 else 200
for conc in [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "1,4,16,32,40").split(",")]:
    run(conc, n_prompt, n_out)
