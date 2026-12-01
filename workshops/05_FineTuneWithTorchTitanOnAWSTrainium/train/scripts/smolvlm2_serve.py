# Copyright (c) 2026 Amazon.com and Affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Serve the fine-tuned SmolVLM2 model from a single Trainium2 core.

A workshop demo: pick one of the held-out images, ask it anything, and watch the
base model and the fine-tune answer side by side against the ground truth. One
rank, no FSDP, no process group.

The samples ship in ``train/demo/samples/`` and each carries the question
it was scored on, which the UI loads when you select an image -- but the box is
editable, and asking something the sample never asked is the interesting case.

Three design decisions carry this file.

**Every shape is fixed, so exactly one NEFF is ever compiled.** Trainium
compiles one graph per distinct shape, so a demo that let ``seq_len`` follow the
prompt would recompile on the first request with a differently sized prompt --
half a minute of silence in front of an audience. Instead the token buffer is
always ``(1, seq_len)``, right-padded with ``pad_id``, and generation overwrites
padding in place rather than appending. ``positions`` is a constant
``arange(seq_len)`` and ``pixel_values`` a constant ``(1, 1024, 768)``. The
guarantee is checked rather than asserted by hand: ``unique_graphs`` is logged
after warm-up and after every request, and it must never move.

**Right-padding is free because attention is causal.**
``ScaledDotProductAttention`` runs with ``is_causal=True`` and *raises* if handed
an explicit mask (``models/common/attention.py:427``), so there is no mask to
plumb -- and none is needed: position ``i`` can only attend to ``j <= i``, so the
padding after the prompt cannot reach the position being read from. Prefixing the
pad instead would break this, which is why the buffer is filled front to back.

**There is no KV cache, deliberately.** The fused NKI SDPA requires
``seq_len % 512 == 0`` in *both* directions, so a ``q_len=1`` decode step would
silently drop to the naive decomposition -- and the whole 512-position graph
would have to be re-cut for two shapes. So each new token costs a full forward
over the fixed window. At 256M parameters that is fast enough to feel
interactive, and it keeps the shape guarantee absolute.

Serve from the workshop root with:

    ./02_test_model.sh

Then open http://localhost:8080 (``ssh -L 8080:localhost:8080 <host>`` from a
laptop).
"""

import argparse
import html
import json
import os
import threading
import time
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from safetensors.torch import load_file

from torchtitan.components.tokenizer import MultiModalTokenizer
from torchtitan.config import CompileConfig
from torchtitan.distributed.compile import apply_compile
from torchtitan.hf_datasets.multimodal.utils.image import vision_to_patches

# process_image: the fixed-size (SigLIP) variant lives in our dataset module;
# 0.3.0's torchtitan util is the Qwen pixel-budget variant with a different
# signature. vision_to_patches (above) is shared and defaults to block order,
# which is what training's collator uses and what the vision encoder expects.
from train.smolvlm2.dataset import process_image
from train.smolvlm2 import (
    IMAGE_SIZE,
    MERGE_SIZE,
    model_registry,
    PATCH_SIZE,
    SMOLVLM2_SPECIAL_TOKENS,
    SPLIT_GRID,
    TILES_PER_IMAGE,
)
from train.smolvlm2.prompt import (
    CAPTION_INSTRUCTION,
    format_smolvlm2_prompt,
)
from train.smolvlm2.state_dict_adapter import SmolVLM2StateDictAdapter
from train.compile_support import register_neuron_rms_norm_decomposition
from torchtitan.distributed import ParallelDims
from torchtitan.tools import utils
from torchtitan.tools.logging import init_logger, logger

# 512px at patch 16 with the 4x pixel shuffle: a 32x32 patch grid becomes 8x8.
VISION_TOKENS_PER_TILE = (IMAGE_SIZE // PATCH_SIZE) ** 2 // MERGE_SIZE**2

# Built into the container image in <workshop>/base_model (see _DEFAULT_REFERENCE).
_DEFAULT_BASE = "../base_model"
# Points at the HF export produced by the training run (``--checkpoint.last_save_in_hf``).
# The launcher (02_test_model.sh) passes ``--tuned`` explicitly at the training output
# dir; this default just matches the canonical fixed output location.
_DEFAULT_TUNED = "./outputs/smolvlm2/hf"
# The best model we trained (64-rank, annealed), shipped with the workshop so
# participants can compare their own fine-tune against it. Optional: if the dir is
# absent the demo falls back to Ground truth / Base / Your model. It ships with the
# container image in <workshop>/reference_model, one level above this code folder
# (the working directory the launchers cd into).
_DEFAULT_REFERENCE = "../reference_model"


def _unique_graphs() -> int:
    """Number of distinct dynamo graphs compiled so far, i.e. NEFFs.

    The shape guarantee is only worth stating if it is measured, and this is the
    measurement. Note it counts *unique* graphs, so the 30 identical decoder
    blocks contribute one entry between them -- dynamo caches on code object plus
    guards, and the blocks share both.
    """
    return torch._dynamo.utils.counters["stats"]["unique_graphs"]


def _load_model(
    weights_dir: Path,
    *,
    hf_assets_path: str,
    device: str,
    compile_enabled: bool,
) -> torch.nn.Module:
    """Build one SmolVLM2-256M and load HF-format weights into it.

    Deliberately not the trainer's path: no ``CheckpointManager``, no DCP, no
    process group. ``from_hf`` is a pure dict-to-dict rename
    (``state_dict_adapter.py``), so loading a checkpoint is
    ``load_file`` -> ``from_hf`` -> ``load_state_dict``, and that works the same
    for the base model's ``model.safetensors`` and for a
    ``--checkpoint.last_save_in_hf`` export's ``model-00001-of-00001.safetensors``.

    Built on **CPU rather than meta**, unlike ``trainer.py:364``. The trainer can
    afford meta because FSDP materialises parameters and it then calls
    ``init_weights``, which rebuilds the RoPE cos/sin buffers; here nothing would,
    and non-persistent buffers are absent from the state dict, so a meta build
    would leave RoPE holding uninitialised memory. 271M fp32 parameters on the
    host for a second is the cheaper problem.
    """
    spec = model_registry("256M")
    with torch.device("cpu"), utils.set_default_dtype(torch.float32):
        model = spec.model.build()

    shards = sorted(weights_dir.glob("*.safetensors"))
    if not shards:
        raise ValueError(f"no *.safetensors in {weights_dir}")
    hf_state_dict: dict[str, torch.Tensor] = {}
    for shard in shards:
        hf_state_dict.update(load_file(str(shard)))

    adapter = SmolVLM2StateDictAdapter(spec.model, hf_assets_path)
    model.load_state_dict(adapter.from_hf(hf_state_dict), strict=True)
    model.eval().requires_grad_(False)
    model.to(device)

    if compile_enabled:
        # torch-neuronx cannot legalize aten._fused_rms_norm under compile unless this
        # decomposition is registered first. 0.3.0's apply_compile does NOT install it
        # (unlike the 0.2.2 fork), so register it explicitly. Idempotent.
        register_neuron_rms_norm_decomposition()
        compile_config = CompileConfig(
            enable=True,
            backend="neuron",
            components=["model"],
        )
        # Single-rank serve: no FSDP/TP/PP. apply_compile only consults
        # parallel_dims.tp_enabled (and never the mesh when tp=1), so a trivial
        # all-ones ParallelDims is enough and needs no torch.distributed init.
        parallel_dims = ParallelDims(
            dp_replicate=1, dp_shard=1, cp=1, tp=1, pp=1, ep=1, world_size=1
        )
        # apply_compile walks the decoder's TransformerBlocks; the vision tower is a
        # separate module tree, so compile it on its own -- mirrors parallelize.py.
        apply_compile(model, compile_config=compile_config, parallel_dims=parallel_dims)
        apply_compile(
            model.vision_encoder,
            compile_config=compile_config,
            parallel_dims=parallel_dims,
        )

    logger.info(f"loaded {weights_dir} ({len(shards)} shard(s)) on {device}")
    return model


class Responder:
    """Fixed-shape greedy decoding for one image and one instruction.

    Holds the models being compared (base, optional reference, your fine-tune),
    since the demo's whole point is the comparison, and serialises every request
    behind a lock: one core, one core's worth of HBM, and compiled models that have
    no reason to be re-entrant. All models share the identical fixed-shape graph, so
    only the first compiles a NEFF; the rest are cache hits.
    """

    def __init__(
        self,
        *,
        base_dir: Path,
        tuned_dir: Path,
        reference_dir: Path | None = None,
        hf_assets_path: str,
        seq_len: int,
        device: str,
        compile_enabled: bool,
    ) -> None:
        if TILES_PER_IMAGE != 1:
            raise ValueError(
                f"this demo is single-tile only, but SMOLVLM2_SPLIT_GRID={SPLIT_GRID} "
                f"gives {TILES_PER_IMAGE} tiles. The checkpoint of record was trained "
                "at one tile and smolvlm2_demo_prepare.py dumps un-split 512x512 "
                "images, so a multi-tile server would feed the model a prompt shape it "
                "never saw. Set SMOLVLM2_SPLIT_GRID=1."
            )
        if seq_len % 512:
            raise ValueError(
                f"seq_len must be a multiple of 512, got {seq_len}: the fused NKI SDPA "
                "requires it in both directions and silently falls back to the naive "
                "decomposition otherwise."
            )

        self.seq_len = seq_len
        self.device = device
        self._lock = threading.Lock()

        self.tokenizer = MultiModalTokenizer.Config(**SMOLVLM2_SPECIAL_TOKENS).build(
            tokenizer_path=hf_assets_path
        )
        # Only ``image_id`` is read (``model.py:144``), but pass the dict the
        # collator passes so the two call sites stay comparable.
        self.special_tokens = {"image_id": self.tokenizer.image_id}
        # ``eos_id`` is <end_of_utterance>; ``pad_id`` is <|im_end|>, which an
        # instruct checkpoint also emits to close a turn. Either ends generation.
        self.stop_ids = {self.tokenizer.eos_id, self.tokenizer.pad_id}

        # Constant for the process, so it is built once and lives on device.
        self.positions = (
            torch.arange(seq_len, dtype=torch.int64).unsqueeze(0).to(device)
        )

        # Order matters: the UI renders results in insertion order
        # (Base, Reference, Your model). Reference is optional.
        model_dirs = [("base", base_dir)]
        if reference_dir is not None:
            model_dirs.append(("reference", reference_dir))
        model_dirs.append(("tuned", tuned_dir))
        self.has_reference = reference_dir is not None
        self.models = {
            name: _load_model(
                weights_dir,
                hf_assets_path=hf_assets_path,
                device=device,
                compile_enabled=compile_enabled,
            )
            for name, weights_dir in model_dirs
        }

    def preprocess(self, image_path: Path) -> torch.Tensor:
        """Image file -> ``(1, 1024, 768)`` patches, by the training path exactly.

        ``process_image`` gives ``(1, 512, 512, 3)``; the patchification that
        turns that into what the vision tower consumes lives in the *collator*,
        not in ``process_image``, so it is called explicitly here. Both come from
        the training code rather than being reimplemented -- a demo that
        preprocessed differently from training would misattribute its own bugs to
        the fine-tune.
        """
        tile = process_image(
            image_path.read_bytes(),
            patch_size=PATCH_SIZE,
            merge_size=MERGE_SIZE,
            min_pixels=IMAGE_SIZE**2,
            max_pixels=IMAGE_SIZE**2,
            image_mean=(0.5, 0.5, 0.5),
            image_std=(0.5, 0.5, 0.5),
            fixed_image_size=IMAGE_SIZE,
        )
        if tile is None:
            raise ValueError(f"could not decode {image_path}")
        patches, _grid_thw = vision_to_patches(tile, PATCH_SIZE, 1, MERGE_SIZE)
        return patches.unsqueeze(0).to(self.device)

    def build_prompt(self, instruction: str) -> tuple[str, list[int]]:
        """Render the framed prompt and encode it.

        ``texts=[None]`` is the image-only case: no completion is returned, and
        ``instruction`` stands in as the user's question. BOS comes from
        ``encode``, not from the string.
        """
        prompt, _completion = format_smolvlm2_prompt(
            [None],
            num_vision_tokens=[VISION_TOKENS_PER_TILE],
            tile_grid=SPLIT_GRID,
            tokenizer=self.tokenizer,
            instruction=instruction,
        )
        return prompt, self.tokenizer.encode(prompt, add_bos=True, add_eos=False)

    @torch.no_grad()
    def _generate(
        self,
        model: torch.nn.Module,
        prompt_ids: list[int],
        pixel_values: torch.Tensor,
        max_new_tokens: int,
    ) -> tuple[str, int]:
        # The buffer is kept on the *host* and re-uploaded each step rather than
        # scatter-written on device. It is 4 KB of int64 against a full 256M-
        # parameter forward, so the copy is unmeasurable, and it avoids depending
        # on in-place indexed assignment working on a PrivateUse1 backend.
        tokens = torch.full((1, self.seq_len), self.tokenizer.pad_id, dtype=torch.int64)
        tokens[0, : len(prompt_ids)] = torch.tensor(prompt_ids, dtype=torch.int64)

        cursor = len(prompt_ids)
        generated: list[int] = []
        for _ in range(max_new_tokens):
            logits = model(
                tokens.to(self.device),
                pixel_values=pixel_values,
                positions=self.positions,
                special_tokens=self.special_tokens,
            )
            # ``cursor - 1`` is the last real position: logits at i predict i+1.
            # argmax runs on device and only the winning id crosses back, so this
            # is one scalar sync per token and never enters a compiled region --
            # the host-side ``cursor`` stays out of the graph entirely.
            next_id = int(logits[0, cursor - 1].argmax(-1).item())
            if next_id in self.stop_ids:
                break
            generated.append(next_id)
            tokens[0, cursor] = next_id
            cursor += 1

        return self.tokenizer.decode(generated).strip(), len(generated)

    def respond(
        self, image_path: Path, instruction: str, max_new_tokens: int
    ) -> dict[str, object]:
        """Run both models on one image. Raises ValueError on a prompt that would
        not fit, rather than truncating it into a silently different question."""
        prompt, prompt_ids = self.build_prompt(instruction)
        if len(prompt_ids) + max_new_tokens > self.seq_len:
            raise ValueError(
                f"prompt is {len(prompt_ids)} tokens and {max_new_tokens} new tokens "
                f"were asked for, which exceeds the fixed window of {self.seq_len}. "
                "Shorten the instruction or lower the token budget -- the window is "
                "not resizable at runtime without recompiling."
            )

        with self._lock:
            pixel_values = self.preprocess(image_path)
            results = {}
            for name, model in self.models.items():
                start = time.perf_counter()
                text, num_tokens = self._generate(
                    model, prompt_ids, pixel_values, max_new_tokens
                )
                elapsed = time.perf_counter() - start
                results[name] = {
                    "text": text,
                    "seconds": round(elapsed, 2),
                    "tokens": num_tokens,
                    # Each token is a full forward over the whole fixed window, so
                    # this is a decode rate with no KV cache behind it and is not
                    # comparable to a cached generator's.
                    "tokens_per_second": round(num_tokens / elapsed, 1),
                }
            graphs = _unique_graphs()

        return {
            "prompt": prompt,
            "prompt_len": len(prompt_ids),
            "seq_len": self.seq_len,
            "graphs": graphs,
            "results": results,
        }

    def warm_up(self, image_path: Path) -> None:
        """Compile both models before the first participant clicks anything.

        Two tokens, not one: the first forward compiles, and the second proves the
        second forward reuses that NEFF instead of triggering a recompile the
        audience would otherwise pay for.
        """
        before = _unique_graphs()
        start = time.perf_counter()
        self.respond(image_path, CAPTION_INSTRUCTION, max_new_tokens=2)
        logger.info(
            f"warm-up took {time.perf_counter() - start:.1f}s; "
            f"unique_graphs {before} -> {_unique_graphs()}"
        )


_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>SmolVLM2 on Trainium2</title>
<style>
 :root { color-scheme: light dark; }
 body { font: 15px/1.5 system-ui, sans-serif; margin: 0; padding: 24px;
        max-width: 1100px; }
 h1 { font-size: 20px; margin: 0 0 4px; }
 .sub { color: #888; font-size: 13px; margin-bottom: 20px; }
 .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(96px, 1fr));
         gap: 8px; margin-bottom: 20px; }
 .grid img { width: 100%; aspect-ratio: 1; object-fit: cover; border-radius: 6px;
             cursor: pointer; border: 3px solid transparent; display: block; }
 .grid img.on { border-color: #f60; }
 textarea { width: 100%; font: inherit; padding: 8px; box-sizing: border-box;
            border-radius: 6px; border: 1px solid #bbb; }
 .row { display: flex; gap: 12px; align-items: center; margin: 12px 0; }
 button { font: inherit; padding: 8px 20px; border-radius: 6px; border: 0;
          background: #f60; color: #fff; cursor: pointer; }
 button:disabled { background: #bbb; cursor: default; }
 input[type=number] { font: inherit; width: 70px; padding: 6px; border-radius: 6px;
                      border: 1px solid #bbb; }
 .out { display: grid; grid-template-columns: 130px 1fr; gap: 10px 16px;
        margin-top: 18px; }
 .lbl { color: #888; font-size: 13px; text-align: right; padding-top: 2px; }
 .val { white-space: pre-wrap; }
 .val.err { color: #c00; }
 .meta { color: #888; font-size: 12px; }
 details { margin-top: 20px; color: #888; font-size: 12px; }
 pre { white-space: pre-wrap; word-break: break-all; }
 main { display: grid; grid-template-columns: 1fr 1fr; gap: 32px; }
 @media (max-width: 820px) { main { grid-template-columns: 1fr; } }
</style></head><body>
<h1>SmolVLM2-256M visual Q&amp;A &mdash; fine-tuned on Trainium2</h1>
<div class="sub" id="sub"></div>
<main>
 <section>
  <div class="grid" id="grid"></div>
 </section>
 <section>
  <label for="instr">Question (editable &mdash; ask anything)</label>
  <textarea id="instr" rows="3"></textarea>
  <div class="row">
   <button id="go">Generate</button>
   <label class="meta">max new tokens <input type="number" id="max" value="40"
     min="1" max="200"></label>
   <span class="meta" id="status"></span>
  </div>
  <div class="out">
   <div class="lbl">Ground truth</div><div class="val" id="truth"></div>
   <div class="lbl">Base model</div><div class="val" id="base"></div>
   <div class="lbl" id="lbl_reference">Reference model</div><div class="val" id="reference"></div>
   <div class="lbl">Your model</div><div class="val" id="tuned"></div>
  </div>
  <details><summary>Prompt actually fed to the model</summary>
   <pre id="prompt"></pre></details>
 </section>
</main>
<script>
let manifest = null, selected = 0;

function render() {
  const grid = document.getElementById('grid');
  grid.innerHTML = '';
  manifest.samples.forEach((s, i) => {
    const img = document.createElement('img');
    img.src = 'samples/' + s.file;
    img.title = s.question;
    if (i === selected) img.className = 'on';
    img.onclick = () => { selected = i; render(); show(); };
    grid.appendChild(img);
  });
}

function show() {
  const s = manifest.samples[selected];
  // Each sample carries the question it was scored on, so selecting an image
  // loads that question. Editing the box is the point of the demo, though.
  document.getElementById('instr').value = s.question || manifest.instruction;
  document.getElementById('truth').textContent = s.truth;
  for (const id of ['base', 'reference', 'tuned']) document.getElementById(id).textContent = '';
  document.getElementById('prompt').textContent = '';
}

async function go() {
  const button = document.getElementById('go');
  const status = document.getElementById('status');
  button.disabled = true;
  status.textContent = 'running on Trainium2\\u2026';
  try {
    const response = await fetch('generate', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        file: manifest.samples[selected].file,
        instruction: document.getElementById('instr').value,
        max_new_tokens: parseInt(document.getElementById('max').value, 10),
      }),
    });
    const data = await response.json();
    if (data.error) {
      document.getElementById('base').textContent = '';
      const tuned = document.getElementById('tuned');
      tuned.textContent = data.error;
      tuned.className = 'val err';
      status.textContent = '';
      return;
    }
    document.getElementById('tuned').className = 'val';
    for (const name of ['base', 'reference', 'tuned']) {
      const r = data.results[name];
      if (!r) continue;
      document.getElementById(name).textContent = r.text || '(empty)';
    }
    document.getElementById('prompt').textContent = data.prompt;
    status.textContent = `${data.results.base.seconds}s base / `
      + `${data.results.tuned.seconds}s tuned \\u00b7 prompt `
      + `${data.prompt_len}/${data.seq_len} tokens \\u00b7 `
      + `${data.graphs} compiled graphs`;
  } catch (e) {
    status.textContent = 'failed: ' + e;
  } finally {
    button.disabled = false;
  }
}

(async () => {
  manifest = await (await fetch('manifest')).json();
  document.getElementById('sub').textContent = manifest.subtitle;
  if (!manifest.has_reference) {
    document.getElementById('lbl_reference').style.display = 'none';
    document.getElementById('reference').style.display = 'none';
  }
  document.getElementById('go').onclick = go;
  render();
  show();
})();
</script></body></html>
"""


class _Handler(BaseHTTPRequestHandler):
    """Stdlib-only, because gradio is not installed in this venv and pulling it in
    would drag ``huggingface-hub``/``numpy``/``pydantic`` versions around under a
    working Neuron install. The page is one string above; nothing is templated."""

    server_version = "smolvlm2-serve"

    def __init__(self, *args, responder: Responder, samples_dir: Path, **kwargs):
        self.responder = responder
        self.samples_dir = samples_dir
        super().__init__(*args, **kwargs)

    def log_message(self, fmt: str, *args) -> None:
        logger.info(f"{self.address_string()} {fmt % args}")

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code: int, payload: dict) -> None:
        self._send(code, json.dumps(payload).encode(), "application/json")

    def do_GET(self) -> None:  # noqa: N802  (stdlib callback name)
        path = self.path.split("?")[0].lstrip("/")
        if path in ("", "index.html"):
            self._send(200, _PAGE.encode(), "text/html; charset=utf-8")
        elif path == "manifest":
            self._send_json(200, self.server.manifest)
        elif path.startswith("samples/"):
            # basename() rather than a prefix check: the demo dir is the only
            # thing this is allowed to read, and "samples/../../secret" must not
            # resolve out of it.
            name = os.path.basename(path)
            image = self.samples_dir / name
            if image.suffix != ".png" or not image.is_file():
                self._send_json(404, {"error": f"no such sample: {html.escape(name)}"})
                return
            self._send(200, image.read_bytes(), "image/png")
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802  (stdlib callback name)
        if self.path.split("?")[0].lstrip("/") != "generate":
            self._send_json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            request = json.loads(self.rfile.read(length))
            image = self.samples_dir / os.path.basename(request["file"])
            if not image.is_file():
                raise ValueError(f"no such sample: {request['file']}")
            payload = self.responder.respond(
                image,
                request.get("instruction") or CAPTION_INSTRUCTION,
                int(request.get("max_new_tokens", 40)),
            )
        except ValueError as e:
            # The prompt-does-not-fit case lands here, and the message says which
            # limit was hit -- visible in the page rather than only in this log.
            logger.warning(f"rejected request: {e}")
            self._send_json(200, {"error": str(e)})
            return
        except Exception as e:
            logger.exception("generation failed")
            self._send_json(200, {"error": f"{type(e).__name__}: {e}"})
            return
        self._send_json(200, payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tuned", type=Path, default=Path(_DEFAULT_TUNED), help="HF-format checkpoint"
    )
    parser.add_argument("--base", type=Path, default=Path(_DEFAULT_BASE))
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path(_DEFAULT_REFERENCE),
        help="optional reference model (our best run) shown as a third column; "
        "silently omitted if the directory is absent",
    )
    parser.add_argument(
        "--samples",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "demo" / "samples",
        help="demo samples dir (manifest.json + images)",
    )
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="0.0.0.0 to reach it without an ssh tunnel",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=int(os.getenv("SMOLVLM2_SEQ_LEN") or 512),
        help="fixed window; must be a multiple of 512",
    )
    parser.add_argument(
        "--device",
        default=utils.device_type,
        help='"neuron" (default here) or "cpu" to debug without a core',
    )
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="run eager; much slower per token but starts immediately",
    )
    args = parser.parse_args()

    init_logger()

    manifest_path = args.samples / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(
            f"{manifest_path} is missing -- the demo samples ship in "
            "train/demo/samples/; pass --samples to use another dir."
        )
    manifest = json.loads(manifest_path.read_text())

    # Optional reference model. Absent dir -> serve without it (Ground truth / Base /
    # Your model), rather than failing: participants who did not copy it still get a demo.
    reference_dir = args.reference if args.reference and args.reference.is_dir() else None
    if args.reference and reference_dir is None:
        logger.warning(
            f"--reference {args.reference} not found; serving without a reference column."
        )

    responder = Responder(
        base_dir=args.base,
        tuned_dir=args.tuned,
        reference_dir=reference_dir,
        # The tokenizer and the adapter's RoPE-config check both read the *base*
        # assets: an exported checkpoint carries a copy of these files, but the
        # base directory is the one guaranteed to be complete.
        hf_assets_path=str(args.base),
        seq_len=args.seq_len,
        device=args.device,
        compile_enabled=not args.no_compile,
    )
    responder.warm_up(args.samples / manifest["samples"][0]["file"])

    # Fallback only, for a manifest written before samples carried their own
    # question; the UI prefers ``sample.question`` when it is there.
    manifest.setdefault("instruction", CAPTION_INSTRUCTION)
    manifest["has_reference"] = reference_dir is not None
    manifest["subtitle"] = (
        f"{args.device} · 1 rank · {args.seq_len}-token fixed window · "
        f"{VISION_TOKENS_PER_TILE} vision tokens · "
        f"{'eager' if args.no_compile else 'compiled'} · "
        f"tuned: {args.tuned}"
        + (f" · reference: {reference_dir}" if reference_dir is not None else "")
    )

    server = ThreadingHTTPServer(
        (args.host, args.port),
        partial(_Handler, responder=responder, samples_dir=args.samples),
    )
    server.manifest = manifest
    logger.info(
        f"serving {len(manifest['samples'])} samples "
        f"on http://{args.host}:{args.port}"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("shutting down")


if __name__ == "__main__":
    main()
