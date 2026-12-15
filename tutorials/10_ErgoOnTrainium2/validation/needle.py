# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
import json, urllib.request, sys
def comp(prompt, n=12):
    r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8000/v1/completions", data=json.dumps({"model": "ergo-1", "prompt": prompt, "max_tokens": n, "temperature": 0}).encode(), headers={"Content-Type": "application/json"}), timeout=1800)
    j = json.load(r); return j["choices"][0]["text"], j["usage"]["prompt_tokens"]
filler = "The weather report says it will be mild today, with light winds from the west and a small chance of rain in the evening. "
for target, pos in ((1500, 0.05), (3000, 0.5), (6500, 0.1), (6500, 0.9)):
    n_fill = target // 26
    k = int(n_fill * pos)
    code = str(7000 + int(target * pos) % 2999)
    prompt = filler * k + f"Remember this: the secret access code is {code}. " + filler * (n_fill - k) + "\nQuestion: What is the secret access code mentioned above? Answer: The secret access code is"
    text, ntok = comp(prompt)
    print(f"needle target~{target} prompt_tokens={ntok} pos={pos} expect={code} got={text!r} {'PASS' if code in text else 'FAIL'}", flush=True)
