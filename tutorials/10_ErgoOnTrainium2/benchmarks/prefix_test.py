# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
import json, time, threading, urllib.request, random
random.seed(7)
PRE = [random.randint(1000,200000) for _ in range(3000)]
def one(suffix, n_out, res, i):
    body={"model":"ergo-1","prompt":PRE+suffix,"max_tokens":n_out,"temperature":0,"stream":True,"ignore_eos":True}
    req=urllib.request.Request("http://127.0.0.1:8000/v1/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
    t0=time.time(); ts=[]
    with urllib.request.urlopen(req,timeout=3600) as r:
        for l in r:
            if l.startswith(b"data:") and b"[DONE]" not in l: ts.append(time.time())
    res[i]=(t0,ts)
def rnd(label,n=8,n_out=100):
    res=[None]*n
    th=[threading.Thread(target=one,args=([random.randint(1000,200000) for _ in range(200)],n_out,res,i)) for i in range(n)]
    t0=time.time(); [t.start() for t in th]; [t.join() for t in th]
    tt=sorted(r[1][0]-r[0] for r in res); tp=sorted((r[1][-1]-r[1][0])/(len(r[1])-1)*1000 for r in res)
    print(f"{label}: n={n} prompt=3200 (3000 shared) TTFT s min/med/max {tt[0]:.1f}/{tt[n//2]:.1f}/{tt[-1]:.1f} | TPOT ms med {tp[n//2]:.0f} | wall {time.time()-t0:.0f}s",flush=True)
rnd("round1 cold prefix"); rnd("round2 warm prefix"); rnd("round3 warm prefix",n=24)
