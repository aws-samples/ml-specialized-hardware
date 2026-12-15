# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
import json, sys, random, urllib.request, torch
def gen(ids, n):
    b={"model":"ergo-1","prompt":ids,"max_tokens":n,"temperature":0,"return_token_ids":True,"skip_special_tokens":False}
    r=urllib.request.Request("http://127.0.0.1:8000/v1/completions",data=json.dumps(b).encode(),headers={"Content-Type":"application/json"})
    return json.load(urllib.request.urlopen(r,timeout=900))["choices"][0]["token_ids"]
random.seed(11)
P=[[1,2,3,4,5,6,7,8], torch.randint(0,262144,(40,),generator=torch.Generator().manual_seed(0)).tolist()]
P+=[[random.randint(1000,200000) for _ in range(n)] for n in (120,300,500,900)]
out=[gen(p,64) for p in P]
json.dump(out, open(sys.argv[1],"w")); print("saved", sys.argv[1], [len(o) for o in out])
