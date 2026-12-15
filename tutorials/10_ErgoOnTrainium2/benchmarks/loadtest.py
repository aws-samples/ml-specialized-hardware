#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""Concurrent streaming load test for the Ergo OpenAI endpoint (localhost).

  python loadtest.py [--base-url http://127.0.0.1:8000/v1] [--model ergo-1]
      [--levels 1,4,16,32,40] [--ramp 40] [--in-tokens 500] [--outs 100,500,2000]
      [--reqs-per-slot 2] [--out /path/to/logs/load.jsonl] [--no-ignore-eos]

Per level c: closed loop, c workers, c*reqs_per_slot requests (min 3). Ramp: N requests
all launched at t=0. Sampling temp 0.7/top_p 0.95, thinking off, no logprobs. Output
length cycles through --outs (ignore_eos so lengths are exact). Every request has a unique
prefix (no prefix-cache hits). Per request: ttft, tpot, completion tokens, error.
Aggregate: output tok/s (whole window) and tok/s in 5 s bins.
"""
import argparse, asyncio, json, statistics as st, time, urllib.request
from openai import AsyncOpenAI

UNIT = ("def handler_{i}(request):\n    value = request.get('key_{i}', {i})\n"
        "    if value > {i}:\n        return {{'status': 'ok', 'value': value * {i}}}\n    return {{'status': 'skip'}}\n\n")


def count_tokens(base, model, text):
    body = json.dumps({"model": model, "prompt": text, "add_special_tokens": False}).encode()
    req = urllib.request.Request(base.replace("/v1", "") + "/tokenize", body, {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=120))["count"]


def make_filler(base, model, target):
    n = max(1, target // 45)
    for _ in range(4):
        c = count_tokens(base, model, "".join(UNIT.format(i=i) for i in range(n)))
        if abs(c - target) < target * 0.03:
            break
        n = max(1, int(n * target / c))
    return "".join(UNIT.format(i=i) for i in range(n))


async def one(client, a, filler, rid, max_tokens, t_base, events):
    msgs = [{"role": "user", "content": f"[request {rid}-{time.time_ns()}] Review this code and describe it in detail.\n\n{filler}"}]
    r = {"id": rid, "max_tokens": max_tokens, "error": None, "tokens": 0}
    t0 = time.perf_counter()
    r["start"] = t0 - t_base
    first = last = None
    prev = 0
    try:
        stream = await client.chat.completions.create(
            model=a.model, messages=msgs, max_tokens=max_tokens, temperature=0.7, top_p=0.95, stream=True,
            stream_options={"include_usage": True, "continuous_usage_stats": True},
            extra_body={"chat_template_kwargs": {"enable_thinking": False}, **({} if a.no_ignore_eos else {"ignore_eos": True})})
        async for ch in stream:
            now = time.perf_counter()
            if ch.usage:
                r["prompt_tokens"] = ch.usage.prompt_tokens
                if ch.usage.completion_tokens > prev:
                    events.append((now - t_base, ch.usage.completion_tokens - prev))
                    prev = ch.usage.completion_tokens
                r["tokens"] = ch.usage.completion_tokens
            if ch.choices and (ch.choices[0].delta.content or getattr(ch.choices[0].delta, "reasoning", None)):
                first = first or now
                last = now
    except Exception as e:
        r["error"] = repr(e)[:200]
    r["ttft"] = None if first is None else first - t0
    r["tpot_ms"] = (last - first) / (r["tokens"] - 1) * 1000 if first and last and r["tokens"] > 1 else None
    r["e2e"] = time.perf_counter() - t0
    return r


def pct(xs, p):
    xs = sorted(x for x in xs if x is not None)
    return None if not xs else xs[min(len(xs) - 1, int(len(xs) * p))]


def summarize(label, res, events, wall, out):
    ok = [r for r in res if not r["error"]]
    tot = sum(r["tokens"] for r in ok)
    bins = {}
    for t, n in events:
        bins[int(t // 5)] = bins.get(int(t // 5), 0) + n
    s = {"label": label, "n": len(res), "errors": len(res) - len(ok), "wall_s": round(wall, 1), "out_tokens": tot,
         "agg_tok_s": round(tot / wall, 2) if wall else None,
         "ttft_p50": pct([r["ttft"] for r in ok], .5), "ttft_p90": pct([r["ttft"] for r in ok], .9), "ttft_max": pct([r["ttft"] for r in ok], 1),
         "tpot_ms_p50": pct([r["tpot_ms"] for r in ok], .5), "tpot_ms_p90": pct([r["tpot_ms"] for r in ok], .9),
         "tok_s_per_5s": [round(bins.get(i, 0) / 5, 1) for i in range(int(wall // 5) + 1)],
         "first_errors": [r["error"] for r in res if r["error"]][:3]}
    print(json.dumps(s, default=lambda x: round(x, 3)), flush=True)
    with open(out, "a") as f:
        f.write(json.dumps({"summary": s, "requests": res}) + "\n")


async def run_level(client, a, filler, c, n, ramp=False):
    outs = [int(x) for x in a.outs.split(",")]
    events, res = [], []
    t_base = time.perf_counter()
    if ramp:
        res = await asyncio.gather(*[one(client, a, filler, f"r{c}-{i}", outs[i % len(outs)], t_base, events) for i in range(n)])
    else:
        q = asyncio.Queue()
        for i in range(n):
            q.put_nowait(i)

        async def worker():
            while not q.empty():
                i = q.get_nowait()
                res.append(await one(client, a, filler, f"c{c}-{i}", outs[i % len(outs)], t_base, events))
        await asyncio.gather(*[worker() for _ in range(c)])
    summarize(("ramp" if ramp else "conc") + str(c), res, events, time.perf_counter() - t_base, a.out)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="ergo-1")
    ap.add_argument("--levels", default="1,4,16,32,40")
    ap.add_argument("--ramp", type=int, default=40)
    ap.add_argument("--in-tokens", type=int, default=500)
    ap.add_argument("--outs", default="100,500,2000")
    ap.add_argument("--reqs-per-slot", type=int, default=2)
    ap.add_argument("--out", default="/path/to/logs/load.jsonl")
    ap.add_argument("--no-ignore-eos", action="store_true")
    a = ap.parse_args()
    client = AsyncOpenAI(base_url=a.base_url, api_key="EMPTY", timeout=7200, max_retries=0)
    filler = make_filler(a.base_url, a.model, a.in_tokens - 40)
    print("filler tokens:", count_tokens(a.base_url, a.model, filler), flush=True)
    for c in [int(x) for x in a.levels.split(",") if x]:
        await run_level(client, a, filler, c, max(3, c * a.reqs_per_slot))
    if a.ramp:
        await run_level(client, a, filler, a.ramp, a.ramp, ramp=True)

asyncio.run(main())
