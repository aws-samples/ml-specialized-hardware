#!/bin/bash
# Copyright (c) 2026 Amazon.com and Affiliates.
# SPDX-License-Identifier: Apache-2.0

# 03_profile_model.sh (OPTIONAL) -- profile a few SmolVLM2 training steps on one
# NeuronCore and view the result in neuron-explorer (per-op FLOPs, DMA bytes, engine
# busy time -> the MFU / roofline picture).
#
# Run from the workshop root (the image's /opt/venv is already on PATH).
#
#   ./03_profile_model.sh                        # --mode all: profile + summary + UI (default)
#   ./03_profile_model.sh --mode profile-only    # just generate the NTFF artifacts
#   ./03_profile_model.sh --mode summary-text    # profile (or reuse) + headless summary
#   ./03_profile_model.sh --mode visualize       # profile (or reuse) + launch the UI
#
# Options:
#   -m, --mode <all|profile-only|summary-text|visualize>   what to do (default: all)
#   -b, --batch <N>          per-core batch size to profile (default: 4)
#   -n, --name <str>         profile display name shown in the UI (default: smolvlm2-profile)
#   -e, --explorer <path>    neuron-explorer binary (default: /opt/aws/neuron/bin/neuron-explorer)
#   -h, --help               show this help
#
# The profiled iteration runs ~300x slower than normal -- that's expected; read the
# device total_time in the report, not host-side timings.
set -eu

cd "$(dirname "$(readlink -f "$0")")"          # workshop root

MODE="all"
PROFILE_BATCH="4"
PROFILE_NAME="smolvlm2-profile"
NEURON_EXPLORER="/opt/aws/neuron/bin/neuron-explorer"
PROFILE_DIR="./outputs/profile"
NDIR="$PROFILE_DIR/profiling/neuron"

usage() { sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'; }

# neuron-explorer logs a benign "invalid DMA duration - transfer rate is invalid" for
# some DMA packets (there is no log-level flag to silence it, and --ignore-dma-trace
# would drop the DMA data we want). Drop just those stderr lines; keep everything else.
NOISE='invalid DMA duration'

while [ $# -gt 0 ]; do
    case "$1" in
        -m|--mode)     MODE="$2"; shift 2 ;;
        -b|--batch)    PROFILE_BATCH="$2"; shift 2 ;;
        -n|--name)     PROFILE_NAME="$2"; shift 2 ;;
        -e|--explorer) NEURON_EXPLORER="$2"; shift 2 ;;
        -h|--help)     usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; echo "Run '$0 --help' for usage." >&2; exit 1 ;;
    esac
done

case "$MODE" in
    all|profile-only|summary-text|visualize) : ;;
    *) echo "--mode must be one of: all | profile-only | summary-text | visualize" >&2; exit 1 ;;
esac

# --- 1. Profile (generate NTFF artifacts). Always for all/profile-only; for the
# view-only modes, reuse an existing capture if present, else make one.
need_profile=0
case "$MODE" in
    all|profile-only) need_profile=1 ;;
    summary-text|visualize) [ -d "$NDIR" ] || need_profile=1 ;;
esac

if [ "$need_profile" = 1 ]; then
    rm -rf "$PROFILE_DIR"
    # Profile on a SINGLE core at a SMALL batch. The NRT device profiler needs ~128 MB
    # of buffers per engine, which does not fit alongside a full batch-24 step (that
    # OOMs with "Failed to allocate ... profiler buffers"), and a single process avoids
    # the multi-rank core-assignment mismatch (rank 0's work can land on a non-zero
    # NeuronCore while capture is pinned to core 0). One core / small batch is the right
    # scope anyway: it shows where a single core's compute goes (per-op FLOPs / MFU).
    # profile_freq 10 / warmup 3 / active 1 -> exactly one device-profiled step (~step 10).
    SMOLVLM2_SPLIT_GRID=1 SMOLVLM2_LOCAL_BATCH_SIZE="$PROFILE_BATCH" NGPU=1 \
    MODULE=train.smolvlm2 CONFIG=smolvlm2_256m \
        ./train/run_neuron.sh \
        --training.steps 12 \
        --metrics.log_freq 1 \
        --debug.seed 42 \
        --profiler.enable-profiling \
        --profiler.enable-neuron-device-profile \
        --profiler.profile-freq 10 \
        --profiler.profiler-warmup 3 \
        --profiler.profiler-active 1 \
        --profiler.neuron-capture-rank 0 \
        --profiler.neuron-capture-cores 0 \
        --compile.enable --compile.backend neuron --compile.components model \
        --dump_folder "$PROFILE_DIR"
fi

if [ "$MODE" = "profile-only" ]; then
    echo "Profile artifacts written under: $NDIR"
    exit 0
fi

# --- 2. Stage a single-rank view: neuron-explorer needs the per-rank capture dir and
# the neffs/ side by side (recycled from the old analyze_profile.sh).
RANK_DIR="$(ls -d "$NDIR"/*_pid_* 2>/dev/null | head -1 || true)"
if [ -z "$RANK_DIR" ] || [ ! -d "$NDIR/neffs" ]; then
    echo "No profile artifacts under $NDIR (expected <rank>_pid_*/ and neffs/)." >&2
    echo "Run with --mode all (or --mode profile-only) first." >&2
    exit 1
fi
STAGE="$NDIR/.view"
rm -rf "$STAGE"; mkdir -p "$STAGE"
cp -al "$RANK_DIR" "$STAGE/$(basename "$RANK_DIR")" 2>/dev/null || cp -a "$RANK_DIR" "$STAGE/$(basename "$RANK_DIR")"
cp -al "$NDIR/neffs" "$STAGE/neffs" 2>/dev/null || cp -a "$NDIR/neffs" "$STAGE/neffs"

# --- 3. Headless summary and/or interactive UI.
if [ "$MODE" = "all" ] || [ "$MODE" = "summary-text" ]; then
    echo "=== neuron-explorer summary (also saved to $NDIR/summary.txt) ==="
    "$NEURON_EXPLORER" view -d "$STAGE" --output-format summary-text --disable-ui \
        2> >(grep -vF "$NOISE" >&2) \
        | tee "$NDIR/summary.txt"
fi
if [ "$MODE" = "all" ] || [ "$MODE" = "visualize" ]; then
    echo "Launching neuron-explorer UI on $STAGE (Ctrl-C to stop)..."
    # The UI (unlike summary-text) requires a unique --display-name for the profile.
    exec "$NEURON_EXPLORER" view -d "$STAGE" --display-name "$PROFILE_NAME" \
        2> >(grep -vF "$NOISE" >&2)
fi
