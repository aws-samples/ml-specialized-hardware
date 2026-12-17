# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
import json, urllib.request, torch
def gen(ids, n):
    b={"model":"ergo-1","prompt":ids,"max_tokens":n,"temperature":0,"return_token_ids":True,"skip_special_tokens":False}
    r=urllib.request.Request("http://127.0.0.1:8000/v1/completions",data=json.dumps(b).encode(),headers={"Content-Type":"application/json"})
    o=json.load(urllib.request.urlopen(r,timeout=600))["choices"][0]
    return o.get("token_ids"), o.get("text")
A=[1,2,3,4,5,6,7,8]
gold=[251352, 251360, 845, 7426, 547, 519, 1897, 251360]
t,x=gen(A,8); print("promptA got ",t); print("promptA gold",gold, "MATCH" if t==gold else "DIFF")
B=torch.randint(0,262144,(40,),generator=torch.Generator().manual_seed(0)).tolist()
t,x=gen(B,1); print("promptB first token got",t,"gold 251336", "MATCH" if t and t[0]==251336 else "DIFF")
