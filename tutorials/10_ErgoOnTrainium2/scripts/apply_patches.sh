#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# usage: apply_patches.sh WORK_DIR   (clones upstream at the base commits and applies the patches)
set -euo pipefail
W=$(readlink -f "${1:?work dir}"); R=$(cd "$(dirname "$0")/.." && pwd); mkdir -p "$W"; cd "$W"
git clone https://github.com/aws-neuron/nki-library nki-library
git -C nki-library checkout 7c9c5314a94c4e78c706d62c0237f6bfbcd8df3e
git -C nki-library apply "$R"/patches/nki-library/*.patch
git clone https://github.com/vllm-project/vllm-neuron vllm-neuron
git -C vllm-neuron checkout 77f7d037ac66196b95f65ff81f8fc0bbcaa8983e
git -C vllm-neuron apply "$R"/patches/vllm-neuron/*.patch
mkdir -p nkilib_patched && cp -r nki-library/src/nkilib_src/nkilib nkilib_patched/
echo "PYTHONPATH=$W/nkilib_patched:$W/vllm-neuron:$R/serving/ergo_vllm_plugin"
