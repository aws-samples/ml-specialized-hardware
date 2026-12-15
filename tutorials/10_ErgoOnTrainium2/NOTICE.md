# Notices
- `patches/nki-library/` is a diff against https://github.com/aws-neuron/nki-library (Apache-2.0), base commit 7c9c531.
- `patches/vllm-neuron/` is a diff against https://github.com/vllm-project/vllm-neuron (Apache-2.0), base commit 77f7d03,
  plus the new directory `vllm_neuron/model/ergo/`.
- Code written for this tutorial (`converter/`, `serving/`, `validation/`, `benchmarks/`, `scripts/`) is licensed under MIT-0, the license of this repository (see the top-level `LICENSE`). Each source file carries an `SPDX-License-Identifier: MIT-0` header.
- The `.patch` files under `patches/` are changes to the Apache-2.0 projects named above and stay under Apache-2.0, with the upstream license headers.
- The Ergo model is `Amazon-FMR/Ergo` on Hugging Face and is governed by its own license
  (amazon-ergo-open-weight-license). Read the model card before use. No weights, tensors or logs are included here.
