# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
import json, time, threading, urllib.request, random, sys
random.seed(5)
def one(n_prompt, n_out, res, idx):
    ids = [random.randint(1000, 200000) for _ in range(n_prompt)]
    body = {"model": "ergo-1", "prompt": ids, "max_tokens": n_out, "temperature": 0, "stream": True, "ignore_eos": True}
    req = urllib.request.Request("http://127.0.0.1:8000/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); ts = []
    with urllib.request.urlopen(req, timeout=7200) as r:
        for line in r:
            if line.startswith(b"data:") and b"[DONE]" not in line: ts.append(time.time())
    res[idx] = (t0, ts)
NS, NOUT, LONG = 40, int(sys.argv[1]), int(sys.argv[2])
res = [None]*(NS+1)
th = [threading.Thread(target=one, args=(500, NOUT, res, i)) for i in range(NS)]
T0 = time.time(); [t.start() for t in th]
time.sleep(float(sys.argv[3]))
tl = time.time(); lt = threading.Thread(target=one, args=(LONG, 20, res, NS)); lt.start()
[t.join() for t in th]; lt.join()
ls, le = res[NS][1][0], res[NS][1][-1]
print("long: start +%.0fs first token +%.0fs end +%.0fs" % (tl-T0, ls-T0, le-T0))
# per-stream gaps during long prefill window [tl, ls]
gaps = []; tot = 0
for r in res[:NS]:
    ts = r[1]
    inwin = [t for t in ts if tl <= t <= ls]
    tot += len(inwin)
    gaps += [b-a for a, b in zip(ts, ts[1:]) if a >= tl and b <= ls]
gaps.sort()
print("short-stream tokens during long prefill: %d (%.1f tok/s agg over %.0fs)" % (tot, tot/(ls-tl), ls-tl))
if gaps: print("inter-token gap ms during long prefill: med %.0f p95 %.0f max %.0f" % (gaps[len(gaps)//2]*1e3, gaps[int(len(gaps)*.95)]*1e3, gaps[-1]*1e3))
ttft = sorted(r[1][0]-r[0] for r in res[:NS]); print("short TTFT s min/med/max %.1f/%.1f/%.1f" % (ttft[0], ttft[NS//2], ttft[-1]))
print("short wall end +%.0fs" % (max(r[1][-1] for r in res[:NS])-T0))
