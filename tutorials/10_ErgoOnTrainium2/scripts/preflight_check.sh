#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# preflight_check.sh - read-only pre-deployment checks for Ergo on a fresh trn2.48xlarge.
# Starts nothing, never opens a device or a port; only reads files, env, process list and sockets.
#
# Configure with environment variables (placeholders shown):
#   VENV=/path/to/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_*   Neuron vLLM venv (version checks)
#   CKPT_DIR=/path/to/Ergo              original MXFP4 checkpoint (config.json + 65 shards)
#   DISK_PATH=/path/to/nvme             filesystem holding model + compile cache (default: CKPT_DIR)
#   PATCHED_ROOT=/path/to/work          output dir of scripts/apply_patches.sh
#   SERVE_SCRIPT=/path/to/serve_validated.sh   script (or a running 'vllm serve') checked for buckets/host
#   PORT=8000                           server port
# Usage: bash preflight_check.sh        exit code = number of FAIL
set -u
VENV=${VENV:-}; CKPT_DIR=${CKPT_DIR:-/path/to/Ergo}; DISK_PATH=${DISK_PATH:-$CKPT_DIR}
PATCHED_ROOT=${PATCHED_ROOT:-/path/to/work}; SERVE_SCRIPT=${SERVE_SCRIPT:-}; PORT=${PORT:-8000}
FAILS=0; WARNS=0
pass() { printf 'PASS  %s\n' "$*"; }
fail() { printf 'FAIL  %s\n' "$*"; FAILS=$((FAILS+1)); }
warn() { printf 'WARN  %s\n' "$*"; WARNS=$((WARNS+1)); }

# 1. devices and LNC (device nodes only; no neuron-ls / runtime calls)
ND=$(ls /dev/neuron[0-9]* 2>/dev/null | wc -l)
[ "$ND" -eq 16 ] && pass "16 Neuron devices (/dev/neuron*)" || fail "expected 16 Neuron devices, found $ND"
if [ "${NEURON_LOGICAL_NC_CONFIG:-}" = "2" ]; then
  pass "NEURON_LOGICAL_NC_CONFIG=2 exported -> $((ND*4)) logical cores (expect 64)"
  [ $((ND*4)) -eq 64 ] || fail "logical cores = $((ND*4)), expected 64"
else
  fail "NEURON_LOGICAL_NC_CONFIG is '${NEURON_LOGICAL_NC_CONFIG:-unset}', expected exported 2 (export NEURON_LOGICAL_NC_CONFIG=2)"
fi

# 2. versions (README Requirements) via package metadata; nothing is imported
PY=python3; [ -n "$VENV" ] && [ -x "$VENV/bin/python" ] && PY="$VENV/bin/python"
[ -z "$VENV" ] && warn "VENV not set, using $(command -v python3 || echo none) for version checks"
ver() { "$PY" - "$@" <<'PYEOF' 2>/dev/null
import sys
from importlib.metadata import version
for n in sys.argv[1:]:
    try: print(version(n)); break
    except Exception: pass
PYEOF
}
chk() { # label, expected-prefix, dist names...
  local label=$1 want=$2; shift 2; local got; got=$(ver "$@")
  if [ -z "$got" ]; then fail "$label not installed (want $want)"
  elif [[ "$got" == "$want"* ]]; then pass "$label $got"
  else fail "$label $got, README wants $want"; fi
}
chk vllm 0.32.0 vllm
chk vllm-neuron 0.32.0.1.3.0 vllm-neuron vllm_neuron
chk nki 0.8.0 nki neuronx-nki
chk neuronx-cc 2.29.16866 neuronx-cc
chk libtorch-neuronx-lite 2.13.0.1.0 libtorch-neuronx-lite
chk torch 2.13.0 torch
chk transformers 5.17.0 transformers

# 3. disk
if [ -d "$DISK_PATH" ]; then
  AV=$(df -PB1 "$DISK_PATH" | awk 'NR==2{print $4}')
  [ "$AV" -ge 3000000000000 ] && pass "free space $((AV/1000000000)) GB >= 3 TB on $DISK_PATH" || fail "free space $((AV/1000000000)) GB < 3 TB on $DISK_PATH"
else fail "DISK_PATH $DISK_PATH not found"; fi

# 4. checkpoint
if [ -f "$CKPT_DIR/config.json" ]; then pass "config.json present in $CKPT_DIR"; else fail "no config.json in $CKPT_DIR"; fi
NS=$(ls "$CKPT_DIR"/*.safetensors 2>/dev/null | wc -l)
[ "$NS" -eq 65 ] && pass "65 safetensors shards" || fail "expected 65 shards, found $NS"

# 5. patches (markers of nki-library 7c9c531 and vllm-neuron 77f7d03 patch sets)
NK=$PATCHED_ROOT/nkilib_patched
if grep -rqs "compact up-only" "$NK" 2>/dev/null; then pass "nki-library patch: compact up-only expert layout in $NK"
else fail "nki-library patch marker 'compact up-only' not found under $NK (run scripts/apply_patches.sh)"; fi
if grep -rqs "skip_gate_proj" "$NK" 2>/dev/null; then pass "nki-library patch: skip_gate_proj path present"; else fail "skip_gate_proj not found under $NK"; fi
VN=$PATCHED_ROOT/vllm-neuron
[ -f "$VN/vllm_neuron/model/ergo/model.py" ] && pass "vllm-neuron patch: Ergo model present" || fail "vllm_neuron/model/ergo/model.py missing under $VN"
if grep -rqs "Round up to a multiple of the floor for every KV dtype" "$VN/vllm_neuron" 2>/dev/null; then pass "vllm-neuron patch: SWA block rounding fix present"
else fail "SWA rounding fix not found under $VN/vllm_neuron"; fi
for pair in "nki-library:7c9c531" "vllm-neuron:77f7d03"; do
  d=$PATCHED_ROOT/${pair%%:*}; b=${pair##*:}
  if [ -d "$d/.git" ]; then
    h=$(git -C "$d" rev-parse HEAD 2>/dev/null)
    [[ "$h" == "$b"* ]] && pass "${pair%%:*} base commit $b" || warn "${pair%%:*} HEAD ${h:0:7} != $b (ok only if patches still apply)"
  fi
done

# 6/7/8. server settings: from SERVE_SCRIPT, else a running 'vllm serve' command line
SRC=""
if [ -n "$SERVE_SCRIPT" ] && [ -f "$SERVE_SCRIPT" ]; then SRC=$(cat "$SERVE_SCRIPT")
elif pgrep -f "vllm serve" >/dev/null 2>&1; then SRC=$(pgrep -af "vllm serve" | head -5)
fi
if [ -z "$SRC" ]; then warn "no SERVE_SCRIPT and no running 'vllm serve': skipping bucket / host / timeout-in-script checks"
else
  grep -q -- "--max-num-batched-tokens" <<<"$SRC" && grep -q "num_batched_tokens_buckets" <<<"$SRC" \
    && pass "max-num-batched-tokens and num_batched_tokens_buckets set" || fail "max-num-batched-tokens / num_batched_tokens_buckets not set"
  grep -q "kv_segment_size_buckets" <<<"$SRC" && pass "kv_segment_size_buckets set" || fail "kv_segment_size_buckets not set"
  if grep -Eq -- "--host[ =](0\.0\.0\.0|::)" <<<"$SRC"; then fail "serve command binds --host 0.0.0.0 / ::"; fi
fi
T=${VLLM_ENGINE_READY_TIMEOUT_S:-}
[ -z "$T" ] && T=$(grep -Eo 'VLLM_ENGINE_READY_TIMEOUT_S=[0-9]+' <<<"$SRC" | tail -1 | cut -d= -f2)
if [ -n "$T" ] && [ "$T" -ge 10800 ] 2>/dev/null; then pass "VLLM_ENGINE_READY_TIMEOUT_S=$T (>= 10800)"
else fail "VLLM_ENGINE_READY_TIMEOUT_S='${T:-unset}', need >= 10800 (export VLLM_ENGINE_READY_TIMEOUT_S=10800)"; fi
LS=$(ss -ltnH "sport = :$PORT" 2>/dev/null | awk '{print $4}')
if [ -z "$LS" ]; then pass "port $PORT not listening yet (nothing bound)"
elif grep -qvE '^(127\.0\.0\.1|\[::1\]):' <<<"$LS"; then fail "port $PORT bound beyond loopback: $(tr '\n' ' ' <<<"$LS")"
else pass "port $PORT bound to loopback only"; fi

echo "----"; echo "$FAILS FAIL, $WARNS WARN"
exit $FAILS
