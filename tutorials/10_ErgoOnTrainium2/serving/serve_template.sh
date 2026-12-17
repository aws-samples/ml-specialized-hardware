#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# TEMPLATE (parameterised, same flags as serve_validated.sh). Only the values in serve_validated.sh are validated.
# usage: serve_template.sh MAX_MODEL_LEN MAX_SEQS "NUM_SEQS_BUCKETS" "TOKEN_BUCKETS" [LOG]
#   e.g. serve_template.sh 8192 4 "[4]" "[1024]"
# Env: PREFIX_CACHING=1 enables prefix caching (default 0 = off); ERGO_KV_CONCURRENCY_OVERRIDE (optional) is passed through.
# kv_segment_size_buckets is fixed to [1024]; the chunk size (last TOKEN_BUCKETS entry) must be one of 512/1024/2048/4096/8192.
# "Config A" (larger max-model-len / more sequences): NOT yet brought up, compile time unknown.
set -euo pipefail
VENV=${VENV:?}; MODEL_DIR=${MODEL_DIR:?}; PATCHED_ROOT=${PATCHED_ROOT:?}
PLUGIN_DIR=${PLUGIN_DIR:-$(cd "$(dirname "$0")" && pwd)/ergo_vllm_plugin}
PREFIX_CACHING=${PREFIX_CACHING:-0}
if [ "$PREFIX_CACHING" = 1 ]; then PC_FLAG=--enable-prefix-caching; else PC_FLAG=--no-enable-prefix-caching; fi
ML=$1; SEQS=$2; NSB=$3; TB=$4; LOG=${5:-serve.log}
MAXTOK=$(echo "$TB" | tr -d '[] ' | awk -F, '{print $NF}')
export PATH=$VENV/bin:/opt/aws/neuron/bin:$PATH
export PYTHONPATH=$PLUGIN_DIR:$PATCHED_ROOT/nkilib_patched:$PATCHED_ROOT/vllm-neuron
export NEURON_SKIP_EFA_AFFINITY=1 VLLM_NEURON_SWITCH_CC=1 NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=10800 VLLM_NEURON_COMPILATION_TIMEOUT=7200 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
# With 40 sequences the 24 GiB per core is nearly full; a 5.16 GiB KV budget crashed on the first requests
# (device Allocation Failure, no room for sampler programs). 0.125 (about 2.76 GiB) worked.
export VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=${VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION:-0.125}
exec vllm serve "$MODEL_DIR" \
  --served-model-name ergo-1 --tokenizer-mode ergo \
  --host 127.0.0.1 --port 8000 \
  --tensor-parallel-size 64 --enable-expert-parallel \
  --distributed-executor-backend mp --dtype bfloat16 \
  --max-model-len "$ML" --max-num-batched-tokens "$MAXTOK" --max-num-seqs "$SEQS" \
  --max-logprobs 0 --no-async-scheduling $PC_FLAG \
  --enable-auto-tool-choice --tool-call-parser ergo --reasoning-parser ergo \
  --no-enable-log-requests \
  --additional-config "{\"logical_nc_config\": 2, \"neuron_config\": {\"kv_segment_size_buckets\": [1024], \"num_batched_tokens_buckets\": $TB, \"num_seqs_buckets\": $NSB}}" \
  > "$LOG" 2>&1
