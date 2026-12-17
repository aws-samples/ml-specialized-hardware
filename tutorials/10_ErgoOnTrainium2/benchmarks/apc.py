# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
import json, time, threading, urllib.request, random, sys
def req(ids, n_out=32, salt=None):
    body = {"model": "ergo-1", "prompt": ids, "max_tokens": n_out, "temperature": 0, "stream": True, "ignore_eos": True}
    if salt: body["cache_salt"] = salt
    r = urllib.request.Request("http://127.0.0.1:8000/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); ts = []; txt = ""
    with urllib.request.urlopen(r, timeout=7200) as f:
        for line in f:
            if line.startswith(b"data:") and b"[DONE]" not in line:
                ts.append(time.time()); 
                try: txt += json.loads(line[5:])["choices"][0]["text"]
                except Exception: pass
    return ts[0]-t0, (ts[-1]-ts[0])/max(len(ts)-1,1)*1000, txt
def rnd(seed, n):
    g = random.Random(seed); return [g.randint(1000, 200000) for _ in range(n)]
which = sys.argv[1]
if which == "t1":
    p = rnd(11, 16000)
    for i in range(3):
        ttft, tpot, txt = req(p, salt="t1"); print("run%d TTFT %.2fs TPOT %.0fms text=%r" % (i, ttft, tpot, txt[:60]), flush=True)
if which == "t2":
    pre = rnd(22, 16000); ends = [rnd(100+i, 500) for i in range(3)]
    base = []
    for i, e in enumerate(ends):
        ttft, _, txt = req(pre+e, salt="cold%d" % i); base.append(txt); print("uncached end%d TTFT %.2fs" % (i, ttft), flush=True)
    for i, e in enumerate(ends):
        ttft, _, txt = req(pre+e, salt="shared"); print("cached  end%d TTFT %.2fs equal=%s" % (i, ttft, txt == base[i]), flush=True)
    # mixed hit/miss concurrently
    res = {}
    def w(k, ids, salt): res[k] = req(ids, salt=salt)
    ths = [threading.Thread(target=w, args=(i, pre+ends[i], "shared" if i % 2 == 0 else "cold%d" % i)) for i in range(3)]
    [t.start() for t in ths]; [t.join() for t in ths]
    for i in range(3): print("concurrent hit/miss end%d TTFT %.2fs equal=%s" % (i, res[i][0], res[i][2] == base[i]), flush=True)
if which == "t4":
    n = int(sys.argv[2]); sysp = rnd(33, 3000)
    def run(salt_fn, label):
        res = [None]*n
        def w(i): res[i] = req(sysp + rnd(500+i, 500), n_out=100, salt=salt_fn(i))
        t0 = time.time(); ths = [threading.Thread(target=w, args=(i,)) for i in range(n)]
        [t.start() for t in ths]; [t.join() for t in ths]
        tt = sorted(r[0] for r in res); tp = sorted(r[1] for r in res)
        print("%s: TTFT min/med/max %.1f/%.1f/%.1f s | TPOT med %.0f ms | wall %.0fs" % (label, tt[0], tt[n//2], tt[-1], tp[n//2], time.time()-t0), flush=True)
    req(sysp + rnd(499, 500), n_out=2, salt="sys")
    run(lambda i: "sys", "shared-prefix hit")
    run(lambda i: "cold%d" % i, "cold (no sharing)")
