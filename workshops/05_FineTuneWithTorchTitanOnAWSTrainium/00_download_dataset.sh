#!/bin/bash
# Copyright (c) 2026 Amazon.com and Affiliates.
# SPDX-License-Identifier: Apache-2.0

# 00_download_dataset.sh -- download the VQA training data and prepare it in the layout
# train/smolvlm2/dataset.py reads:
#
#   dataset/vqa/
#     manifest.json                 {"train_rows": N, "val_rows": M, ...}
#     train/shard-00000.parquet ... columns: image{bytes,path}, question, answer, source
#     val/shard-00000.parquet   ...
#
# Source: the TallyQA, COCO-QA and VSR subsets of HuggingFaceM4/the_cauldron
# (https://huggingface.co/datasets/HuggingFaceM4/the_cauldron, see NOTICE for licenses).
# Each Cauldron row is one image with one or more Q/A turns; we keep ONE turn per image,
# picked deterministically by CRC32 of the image bytes, so every run of this script
# produces byte-identical shards. The subsets are interleaved (seeded, proportional to
# their sizes) because the trainer streams shards front to back without shuffling.
#
# Run from the workshop root (needs `hf`/`huggingface-cli` and pyarrow, both in /opt/venv):
#   ./00_download_dataset.sh
#   ./00_download_dataset.sh --val-rows 1984 --subsets tallyqa,cocoqa,vsr
#
# Options:
#   -s, --subsets <a,b,c>     Cauldron subsets to use (default: tallyqa,cocoqa,vsr)
#   -v, --val-rows <N>        rows held out for validation (default: 1984)
#   -r, --rows-per-shard <N>  rows per parquet shard (default: 2000)
#   -o, --out <dir>           output dir (default: ./dataset/vqa)
#   -c, --cache <dir>         where the raw Cauldron parquet files go (default: ./dataset/raw)
#   -k, --keep-raw            keep the raw download after preparing (default: delete it)
#   -f, --force               rebuild even if <out>/manifest.json already exists
#   -h, --help                show this help
set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")"          # workshop root

SUBSETS="tallyqa,cocoqa,vsr"
VAL_ROWS=1984
ROWS_PER_SHARD=2000
OUT_DIR="./dataset/vqa"
RAW_DIR="./dataset/raw"
KEEP_RAW=0
FORCE=0
SEED=42
REPO="HuggingFaceM4/the_cauldron"

usage() { sed -n '2,31p' "$0" | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
    case "$1" in
        -s|--subsets)        SUBSETS="$2"; shift 2 ;;
        -v|--val-rows)       VAL_ROWS="$2"; shift 2 ;;
        -r|--rows-per-shard) ROWS_PER_SHARD="$2"; shift 2 ;;
        -o|--out)            OUT_DIR="$2"; shift 2 ;;
        -c|--cache)          RAW_DIR="$2"; shift 2 ;;
        -k|--keep-raw)       KEEP_RAW=1; shift ;;
        -f|--force)          FORCE=1; shift ;;
        -h|--help)           usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; echo "Run '$0 --help' for usage." >&2; exit 1 ;;
    esac
done

if [ -f "$OUT_DIR/manifest.json" ] && [ "$FORCE" = 0 ]; then
    echo "Dataset already prepared at $OUT_DIR (use --force to rebuild):"
    cat "$OUT_DIR/manifest.json"
    exit 0
fi

# --- 1. Pick the Hugging Face CLI (`hf` in recent huggingface_hub, else the legacy name).
if command -v hf >/dev/null 2>&1; then
    HF_DL=(hf download)
elif command -v huggingface-cli >/dev/null 2>&1; then
    HF_DL=(huggingface-cli download)
else
    echo "Neither 'hf' nor 'huggingface-cli' found. Install with: pip install -U huggingface_hub" >&2
    exit 1
fi
PYTHON="$(command -v python3 || command -v python)"
"$PYTHON" -c "import pyarrow" 2>/dev/null || {
    echo "pyarrow not found for $PYTHON. Install with: pip install pyarrow" >&2; exit 1; }

# --- 2. Download only the parquet files of the requested subsets.
# The dataset is public; an HF_TOKEN in the environment is used if set (higher rate limits).
mkdir -p "$RAW_DIR"
INCLUDES=()
IFS=',' read -ra SUBSET_LIST <<< "$SUBSETS"
for s in "${SUBSET_LIST[@]}"; do INCLUDES+=(--include "${s}/*.parquet"); done

echo "Downloading ${REPO} subsets [${SUBSETS}] into ${RAW_DIR} ..."
"${HF_DL[@]}" "$REPO" --repo-type dataset --local-dir "$RAW_DIR" "${INCLUDES[@]}"

for s in "${SUBSET_LIST[@]}"; do
    if ! ls "$RAW_DIR/$s"/*.parquet >/dev/null 2>&1; then
        echo "No parquet files downloaded for subset '$s' (looked in $RAW_DIR/$s)." >&2
        exit 1
    fi
done

# --- 3. Convert to one-Q/A-per-row shards + manifest. Written to a temp dir and moved
# into place at the end, so an interrupted run never leaves a half-built dataset behind.
TMP_OUT="${OUT_DIR}.tmp"
rm -rf "$TMP_OUT"
mkdir -p "$TMP_OUT/train" "$TMP_OUT/val"

echo "Preparing VQA shards in ${OUT_DIR} ..."
"$PYTHON" -I - "$RAW_DIR" "$TMP_OUT" "$SUBSETS" "$VAL_ROWS" "$ROWS_PER_SHARD" "$SEED" <<'PY'
import json, random, sys, zlib
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

raw_dir, out_dir, subsets, val_rows, rows_per_shard, seed = sys.argv[1:7]
raw_dir, out_dir = Path(raw_dir), Path(out_dir)
subsets = [s for s in subsets.split(",") if s]
val_rows, rows_per_shard, seed = int(val_rows), int(rows_per_shard), int(seed)

SCHEMA = pa.schema([
    ("image", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
    ("question", pa.string()),
    ("answer", pa.string()),
    ("source", pa.string()),
])

files = {s: sorted((raw_dir / s).glob("*.parquet")) for s in subsets}
sizes = {s: sum(pq.ParquetFile(f).metadata.num_rows for f in fs) for s, fs in files.items()}
total = sum(sizes.values())
if val_rows >= total:
    sys.exit(f"--val-rows {val_rows} >= total rows {total}")
print(f"  source rows: {sizes} (total {total})", flush=True)


def rows(subset):
    """Yield (image, question, answer) per Cauldron row: first image, one CRC-picked turn."""
    for f in files[subset]:
        for batch in pq.ParquetFile(f).iter_batches(batch_size=256, columns=["images", "texts"]):
            for images, texts in zip(batch.column("images").to_pylist(),
                                     batch.column("texts").to_pylist()):
                if not images or not texts or not images[0] or not images[0].get("bytes"):
                    yield None
                    continue
                img = images[0]
                turn = texts[zlib.crc32(img["bytes"]) % len(texts)]
                yield ({"bytes": img["bytes"], "path": img.get("path")},
                       (turn.get("user") or "").strip(),
                       (turn.get("assistant") or "").strip())


class ShardWriter:
    def __init__(self, d):
        self.dir, self.buf, self.idx, self.count = d, [], 0, 0

    def add(self, row):
        self.buf.append(row)
        if len(self.buf) >= rows_per_shard:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        cols = list(zip(*self.buf))
        table = pa.table({n: list(c) for n, c in zip(SCHEMA.names, cols)}, schema=SCHEMA)
        pq.write_table(table, self.dir / f"shard-{self.idx:05d}.parquet")
        self.count += len(self.buf)
        self.idx, self.buf = self.idx + 1, []


rng = random.Random(seed)
val_idx = set(rng.sample(range(total), val_rows))          # exact-size, seeded holdout
train_w, val_w = ShardWriter(out_dir / "train"), ShardWriter(out_dir / "val")

# Seeded interleave: draw the next row from a subset with probability proportional to
# what it has left, so the mix is uniform across the whole stream.
iters = {s: rows(s) for s in subsets}
remaining = dict(sizes)
kept = {s: 0 for s in subsets}
skipped = 0
for i in range(total):
    live = [s for s in subsets if remaining[s] > 0]
    s = rng.choices(live, weights=[remaining[x] for x in live])[0]
    remaining[s] -= 1
    r = next(iters[s])
    if r is None or not r[1] or not r[2]:
        skipped += 1
        continue
    kept[s] += 1
    (val_w if i in val_idx else train_w).add((*r, s))
    if (i + 1) % 20000 == 0:
        print(f"  {i + 1}/{total} rows processed", flush=True)
train_w.flush(); val_w.flush()

manifest = {
    "source": "HuggingFaceM4/the_cauldron",
    "subsets": kept,
    "train_rows": train_w.count,
    "val_rows": val_w.count,
    "train_shards": train_w.idx,
    "val_shards": val_w.idx,
    "skipped_rows": skipped,
    "seed": seed,
    "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}
(out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(manifest, indent=2))
PY

rm -rf "$OUT_DIR"
mv "$TMP_OUT" "$OUT_DIR"

if [ "$KEEP_RAW" = 0 ]; then
    rm -rf "$RAW_DIR"
fi

echo "VQA dataset ready in $OUT_DIR"
