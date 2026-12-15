#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# VALIDATED config (v0.1): TP64 + EP64, LNC=2, max-model-len 8192, 4 sequences, single 1024-token prefill bucket.
# Cold start about 23 minutes. Set: VENV, MODEL_DIR (from make_model_dir.sh), PATCHED_ROOT (from apply_patches.sh), PLUGIN_DIR, LOG.
set -euo pipefail
VENV=${VENV:?path to the Neuron vLLM 0.32 venv}; MODEL_DIR=${MODEL_DIR:?}; PATCHED_ROOT=${PATCHED_ROOT:?}
PLUGIN_DIR=${PLUGIN_DIR:-$(cd "$(dirname "$0")" && pwd)/ergo_vllm_plugin}; LOG=${LOG:-serve.log}
export PATH=$VENV/bin:/opt/aws/neuron/bin:$PATH
export PYTHONPATH=$PLUGIN_DIR:$PATCHED_ROOT/nkilib_patched:$PATCHED_ROOT/vllm-neuron
export NEURON_SKIP_EFA_AFFINITY=1 VLLM_NEURON_SWITCH_CC=1 NEURON_LOGICAL_NC_CONFIG=2
export VLLM_ENGINE_READY_TIMEOUT_S=10800 VLLM_NEURON_COMPILATION_TIMEOUT=7200 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
exec vllm serve "$MODEL_DIR" \
  --served-model-name ergo-1 --tokenizer-mode ergo \
  --host 127.0.0.1 --port 8000 \
  --tensor-parallel-size 64 --enable-expert-parallel \
  --distributed-executor-backend mp --dtype bfloat16 \
  --max-model-len 8192 --max-num-batched-tokens 1024 --max-num-seqs 4 \
  --max-logprobs 0 --no-async-scheduling --no-enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser ergo --reasoning-parser ergo \
  --no-enable-log-requests \
  --additional-config '{"logical_nc_config": 2, "neuron_config": {"kv_segment_size_buckets": [1024], "num_batched_tokens_buckets": [1024], "num_seqs_buckets": [4]}}' \
  > "$LOG" 2>&1
