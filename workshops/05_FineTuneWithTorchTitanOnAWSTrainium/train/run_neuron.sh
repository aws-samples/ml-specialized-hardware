#!/usr/bin/bash
# Copyright (c) 2026 Amazon.com and Affiliates.
# SPDX-License-Identifier: Apache-2.0

# Train torchtitan on AWS Trainium (Neuron) via the out-of-tree `train` package.
# torchtitan is a normal pip install (no editable/local checkout); this script only
# makes `train` importable and sets the Neuron runtime/compiler env.
#
#   ./run_neuron.sh                                        # llama3 debug model, 1 core
#   NGPU=4 CONFIG=llama3_8b ./run_neuron.sh --training.steps 20
#   MODULE=train.smolvlm2 CONFIG=smolvlm2_256m ./run_neuron.sh
#   ./run_neuron.sh --compile.enable --compile.backend neuron --compile.components model
#
# `torchrun` and torchtitan come from the image's /opt/venv, already on PATH. Extra
# args pass through to torchtitan.train.
set -eu

# Make `import train` resolve, from wherever this is run: put the directory that
# CONTAINS train/ (the repo root) on PYTHONPATH. This is the only path this script computes.
PKG_PARENT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
export PYTHONPATH="${PKG_PARENT}${PYTHONPATH:+:$PYTHONPATH}"

NGPU="${NGPU:-1}"
MODULE="${MODULE:-train.llama3}"
CONFIG="${CONFIG:-llama3_debugmodel}"

# Neuron runtime/compiler env.
export NEURON_CC_FLAGS="${NEURON_CC_FLAGS:---hbm-scratchpad-page-size=1024}"
export NEURON_SCRATCHPAD_PAGE_SIZE="${NEURON_SCRATCHPAD_PAGE_SIZE:-1024}"
export USE_NEURON_SCHEDULER_V2="${USE_NEURON_SCHEDULER_V2:-1}"
# Required by torch-neuronx >= 2.14 on an LNC=2 box (trn2), else the first compile
# fails NCC_EVRF066 on set_rng_state.
export NEURON_LOGICAL_NC_CONFIG="${NEURON_LOGICAL_NC_CONFIG:-2}"

# Use the warm compilation caches that ship with the image, so participants skip the
# ~7-min cold compile. The caches are keyed on the graph (config/shapes/code/compiler
# version), so they hit for the canonical runs and cleanly recompile for any other config.
source "${PKG_PARENT}/train/neuron_cache_env.sh"

exec torchrun \
    --nproc_per_node="$NGPU" --rdzv_backend c10d --rdzv_endpoint="localhost:0" \
    --local-ranks-filter 0 --role rank --tee 3 \
    -m torchtitan.train --module "$MODULE" --config "$CONFIG" "$@"
