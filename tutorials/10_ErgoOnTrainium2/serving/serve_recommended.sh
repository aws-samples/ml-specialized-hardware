#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# RECOMMENDED config: 32K context, 48 sequences, prefix caching ON, KV concurrency override 48.
# Set VENV, MODEL_DIR, PATCHED_ROOT (and optionally PLUGIN_DIR). usage: serve_recommended.sh [LOG]
set -euo pipefail
export PREFIX_CACHING=1 ERGO_KV_CONCURRENCY_OVERRIDE=48 VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.17
exec "$(cd "$(dirname "$0")" && pwd)/serve_template.sh" 32768 48 "[4,16,48]" "[128,256,512,1024]" "${1:-serve.log}"
