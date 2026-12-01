#!/bin/bash
# Copyright (c) 2026 Amazon.com and Affiliates.
# SPDX-License-Identifier: Apache-2.0

# Fine-tune SmolVLM2 on cauldron-VQA on AWS Trainium (Neuron).
#
# Writes everything to a FIXED output dir (./outputs/smolvlm2), recreated fresh on
# every run, so the trained model always lands in the same place -- which is what
# 02_test_model.sh loads. A fresh dir also avoids torchtitan's "reused dump_folder
# skips the pretrained load and trains from random init" trap.
#
# Run from the workshop root (the image's /opt/venv is already on PATH):
#   ./01_train.sh                      # full fine-tune
#   SMOLVLM2_LORA=1 ./01_train.sh      # LoRA
# Extra args pass through to torchtitan and override the ones below.
#
# Metrics (loss / grad_norm / throughput, and validation loss) are logged locally,
# offline, to a Trackio SQLite db (nothing uploaded). View them with:
#   trackio show --project "$TRACKIO_PROJECT"
set -eu

cd "$(dirname "$(readlink -f "$0")")"          # code root: ./dataset, ./train resolve

OUTPUT_DIR="./outputs/smolvlm2"                 # same folder, same name, every run
rm -rf "$OUTPUT_DIR"                            # start clean (pretrained load + deterministic output)

export TRACKIO_PROJECT="${TRACKIO_PROJECT:-smolvlm2-neuron}"

# --debug.seed: LoRA adapters are randomly initialised on the device; without a fixed
# seed two LoRA runs diverge from step 1 (full fine-tuning loads every weight and is
# reproducible either way).

SMOLVLM2_SPLIT_GRID=1 SMOLVLM2_LOCAL_BATCH_SIZE=24 NGPU=4 \
MODULE=train.smolvlm2 \
CONFIG=smolvlm2_256m \
    ./train/run_neuron.sh \
    --training.steps 450 \
    --lr_scheduler.warmup_steps 30 \
    --debug.seed 42 \
    --dump_folder "$OUTPUT_DIR" \
    --checkpoint.interval 450 \
    --checkpoint.last_save_in_hf \
    --checkpoint.last_save_model_only \
    --validator.enable \
    --validator.freq 225 \
    --validator.steps 17 \
    --metrics.enable-trackio \
    --compile.enable \
    --compile.backend neuron \
    --compile.components model \
    "$@"

# torchtitan writes the final HF export into checkpoint/step-<N>/. Point a fixed,
# stable path (./outputs/smolvlm2/hf) at it so 02_test_model.sh always finds the model.
LAST_STEP="$(ls -1dv "$OUTPUT_DIR"/checkpoint/step-* 2>/dev/null | tail -1 || true)"
if [ -n "$LAST_STEP" ]; then
    ln -sfn "checkpoint/$(basename "$LAST_STEP")" "$OUTPUT_DIR/hf"
    echo "Trained model (HF export) -> $OUTPUT_DIR/hf  ($(basename "$LAST_STEP"))"
fi
