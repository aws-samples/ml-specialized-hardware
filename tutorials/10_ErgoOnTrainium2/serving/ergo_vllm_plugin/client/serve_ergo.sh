#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# Skeleton `vllm serve` for Ergo on trn2.48xlarge (localhost only). NOT validated:
# the model port (the model port) owns the neuron_config values marked TODO.
# Shape taken from gpt_oss/120b/mxfp4/multinode_DI/run_decode.sh (TP x DP, EP over all
# ranks, mp executor) and non_DI/run_tp8.sh. trn2.48xlarge = 64 logical cores at LNC=2
# -> TP16 x DP4 = 64.
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/path/to/Ergo-fp8}"
VENV=${VENV:-/opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0}
LOG_DIR=./logs; mkdir -p "$LOG_DIR"
source "$VENV/bin/activate"

# Ergo serving plugin: parsers 'ergo' + config fallback, loaded as vllm.general_plugins
# entry point in API server AND engine/worker processes (dist-info is in this dir).
export PYTHONPATH="/path/to/ergo-trn2/serving/ergo_vllm_plugin${PYTHONPATH:+:$PYTHONPATH}"
# Use the port checkout instead of the venv's vllm_neuron (branch ergo-port):
# export PYTHONPATH="/path/to/vllm-neuron:$PYTHONPATH"

export VLLM_NEURON_COMPILATION_TIMEOUT=7200      # TODO tune: 1T-class model, cold compile is long
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
export NEURON_LOGICAL_NC_CONFIG=2

MAX_LEN="${MAX_LEN:-65536}"          # covers the 32K long-prompt case + output
MAX_SEQS="${MAX_SEQS:-4}"            # per DP rank

exec vllm serve "$MODEL_DIR" \
    --served-model-name ergo-1 \
    --tokenizer-mode ergo \
    --host 127.0.0.1 --port 8000 \
    --tensor-parallel-size 16 \
    --data-parallel-size 4 \
    --enable-expert-parallel \
    --distributed-executor-backend mp \
    --optimization-level 2 \
    --dtype bfloat16 \
    --max-model-len "$MAX_LEN" \
    --max-num-batched-tokens 8192 \
    --max-num-seqs "$MAX_SEQS" \
    --max-logprobs 0 \
    --no-disable-hybrid-kv-cache-manager \
    --hf-overrides '{"quantization_config": {}}' \
    --enable-auto-tool-choice \
    --tool-call-parser ergo \
    --reasoning-parser ergo \
    --no-enable-log-requests \
    --additional-config '{
        "logical_nc_config": 2,
        "neuron_config": {
            "quantization": "mxfp4",
            "kv_segment_size_buckets": [8192, 32768, 65536],
            "num_batched_tokens_buckets": [8192],
            "num_seqs_buckets": [4]
        }
    }' 2>&1 | tee -a "$LOG_DIR/serve.log"
# Notes
#  * Sampling defaults (temperature 1.0, top_p 0.99, stop ids 1 and 248) come from
#    $MODEL_DIR/generation_config.json (--generation-config auto is the default).
#  * Chat template = $MODEL_DIR/chat_template.jinja, picked up by the stock HF renderer.
#  * Without the entry point (e.g. PYTHONPATH not propagated) fall back to:
#      --tool-parser-plugin /path/to/ergo-trn2/serving/ergo_vllm_plugin/ergo_parser_plugin.py \
#      --reasoning-parser-plugin /path/to/ergo-trn2/serving/ergo_vllm_plugin/ergo_parser_plugin.py
#    (then the engine-core process lacks the plugin: only OK if no reasoning-parser-
#    dependent structured outputs are used).
