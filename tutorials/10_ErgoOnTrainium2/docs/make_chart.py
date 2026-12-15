# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""Regenerate the results chart from the measured points below. Needs matplotlib.
Run: python -I docs/make_chart.py docs/img/ergo_trn2_results.png"""
import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, GREEN, RED = "#1f6feb", "#2da44e", "#d1242f"
fig, ax = plt.subplots(2, 2, figsize=(12, 8))

a = ax[0][0]  # throughput
conc = [1, 16, 40, 48]; agg = [11.2, 160.8, 281, 338]
a.plot(conc, [11.3, 160, 283, 340], "o--", color="#8c959f", lw=1, ms=4, label="48 seqs (before 256 bucket)")
a.plot(conc, agg, "o-", color=BLUE, lw=2, ms=7, label="recommended config")
a.legend(fontsize=8, loc="upper left")
for x, y in zip(conc, agg): a.annotate(f"{y:g}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center")
a.set_ylim(0, 400); a.set_xlabel("concurrent requests"); a.set_ylabel("aggregate tok/s")
a.set_title("Throughput, recommended config (500-token prompts, 200 out)", fontsize=9)

a = ax[0][1]  # per-stream ms/token
ms = [90, 123, 202, 215]
a.plot(conc, [89, 124, 202, 213], "o--", color="#8c959f", lw=1, ms=4, label="48 seqs (before 256 bucket)")
a.plot(conc, ms, "o-", color=RED, lw=2, ms=7, label="recommended config")
a.legend(fontsize=8, loc="lower right")
for x, y in zip(conc, ms): a.annotate(f"{y} ms", (x, y), textcoords="offset points", xytext=(0, 8), ha="center")
a.set_ylim(0, 260); a.set_xlabel("concurrent requests"); a.set_ylabel("ms per token per stream (median)")
a.set_title("Per-stream time per token, recommended config", fontsize=9)

a = ax[1][0]  # TPOT vs context
ctx = [4, 16, 31]; tpot = [89, 89, 88]
a.plot(ctx, tpot, "o-", color=BLUE, lw=2, ms=7)
for x, y in zip(ctx, tpot): a.annotate(f"{y} ms", (x, y), textcoords="offset points", xytext=(0, 8), ha="center")
a.set_ylim(0, 120); a.set_xlabel("cached context (K tokens)"); a.set_ylabel("ms per token (batch 1)")
a.set_title("Decode speed vs context (flat), initial config", fontsize=9)

a = ax[1][1]  # worst TTFT
ct = [40, 48]; tt = [24.3, 29.1]
a.plot([1, 16, 40, 48], [0.7, 9.7, 24, 29], "o--", color="#8c959f", lw=1, ms=4, label="48 seqs (before 256 bucket)")
a.plot(ct, tt, "o-", color=GREEN, lw=2, ms=7, label="recommended config")
a.legend(fontsize=8, loc="upper left")
for x, y in zip(ct, tt): a.annotate(f"{y:g} s", (x, y), textcoords="offset points", xytext=(0, 8), ha="center")
a.set_ylim(0, 35); a.set_xlabel("concurrent requests"); a.set_ylabel("worst time to first token (s)")
a.set_title("Worst TTFT, recommended config (40 and 48 measured)", fontsize=9)

for s in ax.flat: s.grid(alpha=.25)
fig.suptitle("Ergo (1.1T MoE) on one trn2.48xlarge, TP64/EP64, FP8 experts (measured)", fontsize=11)
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=130)
