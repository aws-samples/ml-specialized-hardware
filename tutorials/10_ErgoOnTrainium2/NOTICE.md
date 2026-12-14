# Notices
- `patches/nki-library/` is a diff against https://github.com/aws-neuron/nki-library (Apache-2.0), base commit 7c9c531.
- `patches/vllm-neuron/` is a diff against https://github.com/vllm-project/vllm-neuron (Apache-2.0), base commit 77f7d03,
  plus the new directory `vllm_neuron/model/ergo/`.
- Code in `converter/`, `serving/`, `validation/` and `scripts/` is provided under Apache-2.0 (same terms as the upstream projects).
- The Ergo model is `Amazon-FMR/Ergo` on Hugging Face and is governed by its own license
  (amazon-ergo-open-weight-license). Read the model card before use. No weights, tensors or logs are included here.
