#!/bin/bash
# Copyright (c) 2026 Amazon.com and Affiliates.
# SPDX-License-Identifier: Apache-2.0

# Serve the SmolVLM2 model you trained with ./01_train.sh in a browser UI, on one
# NeuronCore. Ask the sample images questions and compare against the base model.
#
# Run from the workshop root (the image's /opt/venv is already on PATH):
#   ./02_test_model.sh                 # then open the printed URL
#   ./02_test_model.sh --port 9000 --host 0.0.0.0
set -eu

cd "$(dirname "$(readlink -f "$0")")"          # workshop root

OUTPUT_DIR="./outputs/smolvlm2"
if [ ! -e "$OUTPUT_DIR/hf" ]; then
    echo "No trained model at $OUTPUT_DIR/hf -- run ./01_train.sh first." >&2
    exit 1
fi

# Make train importable and set the Neuron env. The demo builds the model with
# the SAME vision geometry training used (SMOLVLM2_SPLIT_GRID=1 = one 512x512 tile), or
# the trained weights won't match the graph.
export PYTHONPATH="${PWD}${PYTHONPATH:+:$PYTHONPATH}"
export SMOLVLM2_SPLIT_GRID=1
export NEURON_LOGICAL_NC_CONFIG="${NEURON_LOGICAL_NC_CONFIG:-2}"
export NEURON_CC_FLAGS="${NEURON_CC_FLAGS:---hbm-scratchpad-page-size=1024}"
# This folder is <workshop>/code; the base model, the reference model and the warm
# compilation caches ship with the container image one level up, in <workshop>/ (/opt/workshop).
WORKSHOP_DIR="$(dirname "$PWD")"
source ./train/neuron_cache_env.sh

# serve defaults: --tuned ./outputs/smolvlm2/hf, --base the base model, --port 8080.
# Warm-up compiles a small inference NEFF before serving (~1-2 min cold; a cache hit
# with the image's warm caches). Extra args pass through.
# The UI compares four answers per image: Ground truth | Base model | Reference model
# (our best 64-rank model, ../reference_model) | Your model (what you just trained).
exec python -u train/scripts/smolvlm2_serve.py \
    --tuned "$OUTPUT_DIR/hf" \
    --base "${BASE_MODEL:-${WORKSHOP_DIR}/base_model}" \
    --reference "${REFERENCE_MODEL:-${WORKSHOP_DIR}/reference_model}" \
    "$@"
