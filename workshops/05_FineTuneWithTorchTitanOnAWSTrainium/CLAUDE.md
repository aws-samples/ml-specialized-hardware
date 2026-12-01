<!-- Copyright (c) 2026 Amazon.com and Affiliates. -->
<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# AIM334 — torchtitan on AWS Trainium: guide for Claude

This repo is the AIM334 workshop: fine-tune SmolVLM2-256M on Trainium with public
**torchtitan 0.3.0**, then port a model of your own. It runs in the workshop container
image, with this repo at `/opt/workshop/code`. The Python environment is `/opt/venv`
(already on `PATH`, nothing to install), and the model weights and warm NEFF cache sit one
level up, in `/opt/workshop/`.

## Where things are

| path | what it is |
|---|---|
| `00_download_dataset.sh` | downloads the Cauldron VQA subsets and prepares `dataset/vqa/` — run once before anything else |
| `01_train.sh`, `02_test_model.sh`, `03_profile_model.sh` | the main workshop: train SmolVLM2, test it in a browser UI, profile it — see `README.md` |
| `train/` | the out-of-tree package with all the Neuron-specific code; torchtitan itself is an unmodified pip install |
| `train/smolvlm2/`, `train/llama3/` | finished Neuron ports (a VLM and a text model), the templates to imitate |
| `train/{checkpoint,validate,compile_support,metrics}.py` | the shared Neuron shims |
| `train/run_neuron.sh` | the launcher; always go through it |
| `train/porting_qwen/reference/qwen2_vl/` | HuggingFace's Qwen2-VL code, the architecture reference for the Qwen port — read it, never import it |
| `dataset/vqa/` | the VQA training shards (not in git; built by `00_download_dataset.sh`) |
| `../base_model/`, `../reference_model/` | SmolVLM2-256M base and the reference fine-tune (in the image) |
| `../qwen2_vl/` | Qwen2-VL-2B-Instruct weights (in the image) |
| `../neff-cache/` | warm NEFF cache for the canonical `01_train.sh` run (in the image) |

## Porting a model: read the task file first

- **Qwen2-VL-2B, the porting task** → [`TASK_porting_Qwen2VL.md`](TASK_porting_Qwen2VL.md):
  the milestones with their definitions of done, and the full porting guide.
- **Any other small model** (e.g. SmolVLM2-500M, SmolLM2-360M) →
  [`TASK_porting_SmolVLM2.md`](TASK_porting_SmolVLM2.md): the general Neuron porting guide.

Read the matching file in full before writing code. New code goes in a new package under
`train/` (e.g. `train/qwen2vl/`); never edit torchtitan, and never monkeypatch it.
