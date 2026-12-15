#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""Stream ONE long generation and record decode speed per 1K-token window.

  python longgen.py [N=20000] [PROMPT] [--base-url http://127.0.0.1:8000/v1]
                    [--model ergo-1] [--csv longgen.csv] [--window 1000]

Temperature 0, ignore_eos (so exactly N tokens are produced unless the server
stops earlier), thinking off. Writes one CSV row per window:
  window_idx, tokens_end, ms_per_token, tok_per_s, elapsed_s
and prints the same plus first/last-window ratio, to show decode speed stays flat.
Needs max_model_len >= prompt tokens + N. Token counts come from the server's
continuous usage stats (one count per streamed chunk, so speculative or multi-token
chunks are handled).
"""
import argparse, csv, sys, time
from openai import OpenAI

ap = argparse.ArgumentParser()
ap.add_argument("n", nargs="?", type=int, default=20000)
ap.add_argument("prompt", nargs="?", default="Write a very long, detailed technical essay about the history of computing, "
                "one section per decade, and keep going without concluding.")
ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
ap.add_argument("--model", default="ergo-1")
ap.add_argument("--csv", default="longgen.csv")
ap.add_argument("--window", type=int, default=1000)
a = ap.parse_args()

client = OpenAI(base_url=a.base_url, api_key="EMPTY", timeout=24 * 3600, max_retries=0)
t0 = time.perf_counter()
stream = client.chat.completions.create(
    model=a.model, messages=[{"role": "user", "content": a.prompt}], max_tokens=a.n, temperature=0, stream=True,
    stream_options={"include_usage": True, "continuous_usage_stats": True},
    extra_body={"ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False}})

rows, n_done, win_start_t, win_start_n, first_t = [], 0, None, 0, None
for ch in stream:
    if not ch.usage:
        continue
    now = time.perf_counter()
    n = ch.usage.completion_tokens
    if n <= n_done:
        continue
    if first_t is None:
        first_t = win_start_t = now          # window 0 starts at the first token (excludes TTFT)
        win_start_n = n
    n_done = n
    while n_done - win_start_n >= a.window:
        # attribute the window to the time between its boundary crossings
        dt = now - win_start_t
        k = n_done - win_start_n
        ms = dt / k * 1000
        rows.append((len(rows), win_start_n + k, round(ms, 2), round(1000 / ms, 2), round(now - t0, 1)))
        print("window %d  tokens %d  %.1f ms/token  %.2f tok/s  t=%.0fs" % rows[-1], flush=True)
        win_start_n += k
        win_start_t = now

with open(a.csv, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["window_idx", "tokens_end", "ms_per_token", "tok_per_s", "elapsed_s"])
    w.writerows(rows)
if len(rows) >= 2:
    print("first window %.1f ms/tok, last window %.1f ms/tok, ratio last/first %.3f; total tokens %d, wall %.0fs"
          % (rows[0][2], rows[-1][2], rows[-1][2] / rows[0][2], n_done, time.perf_counter() - t0))
print("csv:", a.csv)
