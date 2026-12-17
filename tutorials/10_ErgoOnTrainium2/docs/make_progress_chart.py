# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""Performance progression across measured builds. Needs matplotlib.
Run: python -I docs/make_progress_chart.py docs/img/ergo_trn2_progress.png"""
import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

stages = ["Initial", "48 seqs", "+256\nbucket", "+optional\nspeedups"]
BLUE, GREY, GREEN = "#1f6feb", "#8c959f", "#2da44e"
cols = [GREY, GREY, BLUE, GREEN]
fig, ax = plt.subplots(1, 4, figsize=(15, 3.8))

def bars(a, vals, title, ylabel, fmt="{:g}"):
    xs = [i for i, v in enumerate(vals) if v is not None]
    ys = [vals[i] for i in xs]
    a.bar(xs, ys, color=[cols[i] for i in xs], width=0.65)
    for x, y in zip(xs, ys): a.annotate(fmt.format(y), (x, y), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=9)
    a.set_xticks(range(len(stages))); a.set_xticklabels(stages, fontsize=8)
    a.set_title(title, fontsize=9); a.set_ylabel(ylabel, fontsize=8); a.set_ylim(0, max(ys) * 1.22)

bars(ax[0], [89, 89, 90, 74], "Single stream: time per token", "ms per token")
bars(ax[1], [304, 340, 338, 385.5], "Aggregate decode at max concurrency\n(initial: 40 streams; others: 48)", "tok/s")
bars(ax[2], [None, 3.1, 1.9, 1.9], "8 agents, warm 3K shared prefix:\nmedian first-token wait", "seconds")
bars(ax[3], [None, 0.790, 0.790, 0.584], "Decode MoE kernel, 4 tokens\n(standalone, Ergo per-rank shape)", "ms per call", "{:.3f}")
fig.suptitle("Measured performance by build (500-token prompts)", fontsize=10)
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=130)
