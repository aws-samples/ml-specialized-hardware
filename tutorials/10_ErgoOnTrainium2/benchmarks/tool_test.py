# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
import json, urllib.request, time
tools=[{"type":"function","function":{"name":"run_tests","description":"Run the test suite for a package","parameters":{"type":"object","properties":{"package":{"type":"string"}},"required":["package"]}}}]
def chat(msgs):
    b={"model":"ergo-1","messages":msgs,"tools":tools,"max_tokens":400,"temperature":0}
    r=urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions",data=json.dumps(b).encode(),headers={"Content-Type":"application/json"})
    t=time.time(); o=json.load(urllib.request.urlopen(r,timeout=600)); return o["choices"][0]["message"],time.time()-t
m=[{"role":"user","content":"CI failed on package ledger-core. Run its tests and tell me the result."}]
a,t=chat(m); print("turn1",round(t,1),"s tool_calls:",a.get("tool_calls"))
if a.get("tool_calls"):
    c=a["tool_calls"][0]; m+=[a,{"role":"tool","tool_call_id":c["id"],"content":"FAILED test_balance_rounding: expected 10.01 got 10.00 (1 failed, 41 passed)"}]
    a2,t2=chat(m); print("turn2",round(t2,1),"s:",(a2.get("content") or "")[:300])
