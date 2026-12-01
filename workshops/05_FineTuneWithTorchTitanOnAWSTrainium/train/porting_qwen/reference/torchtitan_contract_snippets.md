<!-- Copyright (c) 2026 Amazon.com and Affiliates. -->
<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# torchtitan contract snippets — generic glue for a Neuron VLM port

These are **generic torchtitan boilerplate patterns**, with `PLACEHOLDERS` for everything
model-specific. They exist so you don't have to read torchtitan source to discover the
*shape* of its Config objects and extension points — the single biggest time sink in a port.

**They are glue, not the port.** None of the model's actual logic is here — not the
architecture, not the RoPE layout, not the positions algorithm, not the key map. You still
assemble those yourself from the task file + the HF reference. Copy a snippet, then fill the
placeholders from your model's `config.json` and the HF reference.

---

## 1. `ModelSpec` the registry returns

`model_registry()` returns a `ModelSpec` with several **required** fields. Copy the full
field list from `train/smolvlm2/__init__.py` (it is the authoritative, shipped example);
the fields people miss are:

```python
from torchtitan.distributed.pipeline_parallel import pipeline_llm

return ModelSpec(
    name="PLACEHOLDER",
    model=YourModel.Config(...),            # your model's Config
    parallelize_fn=your_parallelize_fn,     # section 4
    pipelining_fn=pipeline_llm,             # required even if you never pipeline
    state_dict_adapter=YourStateDictAdapter,# the class, not an instance
    post_optimizer_build_fn=None,
    # ...plus the optimizer/lr-scheduler/loss builder fields — copy them from smolvlm2
)
```

Your model's **`Config` must implement `get_nparams_and_flops(self, model, seq_len)`** —
reuse the smolvlm2 shape; subtract the vision-tower params so the reported MFU is a
decoder-only lower bound.

---

## 2. Hand-built GQA attention `Config` (when the text model has q/k/v bias)

`make_gqa_config()` has no `bias` argument and requires `param_init`. If your decoder has
biased q/k/v (many do), build the `Config` directly and omit `param_init` (weights come from
your checkpoint):

```python
# QKVLinear builds wk AND wv from the single `wkv` entry; set bias on each projection.
attn = GQAttention.Config(
    qkv_linear=QKVLinear.Config(
        wq=Linear.Config(in_dim=DIM, out_dim=N_HEADS * HEAD_DIM, bias=True),
        wkv=Linear.Config(in_dim=DIM, out_dim=N_KV * HEAD_DIM, bias=True),  # -> wk, wv
    ),
    wo=Linear.Config(in_dim=N_HEADS * HEAD_DIM, out_dim=DIM, bias=False),
    n_heads=N_HEADS, n_kv_heads=N_KV,
    head_dim=HEAD_DIM,          # set EXPLICITLY — GQAttention only applies the
                                 # head_dim**-0.5 scaling when head_dim is given.
    rope=YourRoPE.Config(...),   # your RoPE subclass
)
```

Same idea for the SwiGLU MLP: `make_ffn_config` requires `param_init`, so build
`FeedForward.Config(w1=..., w2=..., w3=...)` directly (with `bias` if the model has it).

---

## 3. A hand-written module that passes `verify_module_protocol`

Hand-written submodules (e.g. a vision block/tower) must subclass torchtitan's **`Module`**
(not bare `nn.Module`), carry a nested `Config`, hold children in torchtitan's **`ModuleList`**,
and apply activations **functionally** (a bare `nn.GELU()` submodule is rejected by the
protocol check):

```python
from dataclasses import dataclass
import torch.nn.functional as F
from torchtitan.protocols.module import Module, ModuleList

class YourBlock(Module):
    @dataclass
    class Config(Module.Config):
        dim: int = 0
        # ... your fields ...

    def __init__(self, config: "YourBlock.Config"):
        super().__init__(config)
        # ... build sublayers ...

    def forward(self, x):
        x = F.gelu(x)            # functional, NOT self.act = nn.GELU()
        return x

class YourTower(Module):
    @dataclass
    class Config(Module.Config):
        layers: list = ...       # list of block Configs

    def __init__(self, config):
        super().__init__(config)
        self.layers = ModuleList([b.build() for b in config.layers])  # NOT nn.ModuleList
```

(Any subclass of a torchtitan module needs its own nested `class Config(Parent.Config)`,
even an empty `pass` one — `Config.build()` constructs the class that owns the `Config`.)

Geometry buffers (RoPE caches, masks) must be `persistent=False` and rebuilt after
`to_empty()` in an `_init_self_buffers(self, *, buffer_device=None)` — copy that pattern from
`torchtitan/models/common/rope.py` / smolvlm2's vision encoder.

---

## 4. `config_registry.py` and `parallelize.py`

These are **~90% identical to `train/smolvlm2/`** — copy both and change only the model spec,
the dataloader geometry, and the dims. The load-bearing, easy-to-miss bits:

```python
# config_registry.py
register_neuron_rms_norm_decomposition()          # call at import, before any compile
Trainer.Config(
    loss=ChunkedLossWrapper.Config(
        loss_fn=CrossEntropyLoss.Config(global_vocab_size=decoder_vocab_size(spec))),
    parallelism=ParallelismConfig(data_parallel_shard_degree=-1,
                                  spmd_backend="partial_dtensor"),   # not full_dtensor
    checkpoint=NeuronCheckpointManager.Config(enable=True, initial_load_in_hf=True,
                                              initial_load_model_only=True,
                                              initial_load_path=os.path.abspath(HF_DIR)),
    validator=NeuronValidator.Config(...),
    # lr lives in optimizer_kwargs — expose it via an env var; --optimizer.lr does NOT work
)
```

```python
# parallelize.py: shard a big vision tower PER BLOCK, then as a whole, or the monolithic
# all-gather dies in the Neuron runtime at step 1.
for block in model.vision_encoder.layers:
    apply_fsdp_to_vision_encoder(block, dp_mesh, ...)
apply_fsdp_to_vision_encoder(model.vision_encoder, dp_mesh, ...)
```

---

## 5. CPU parity harness template (milestone 3)

A ready-made shape for "compare my port to HF on CPU" — fill in model construction and the
input you feed both. Keep the HF import **in this scratch script only**; your package must
never import `transformers.models.<model>`.

```python
import torch
# build YOUR model on meta -> to_empty -> init_weights, load the checkpoint through your
# adapter's from_hf + load_state_dict(strict=False)  (expect exactly lm_head.weight missing)
model = load_your_model(WEIGHTS).eval()

from transformers import AutoModelForCausalLM  # or the model's specific HF class
hf = AutoModelForCausalLM.from_pretrained(WEIGHTS, dtype=torch.float32).eval()

tokens = ...   # same input ids for both
with torch.no_grad():
    mine = model(tokens, ...).float()
    ref  = hf(input_ids=tokens, ...).logits.float()
print("max|Δ|", (mine - ref).abs().max().item(),
      "argmax match", torch.equal(mine.argmax(-1), ref.argmax(-1)))
# repeat with the image path; a correct port matches HF's argmax at every position.
```

**For the image / full-VLM path in transformers 5.16, the HF call REQUIRES `mm_token_type_ids`**
(a `(batch, seq)` tensor, 0 for text / 1 for image tokens) alongside `input_ids` and
`image_grid_thw` — and `get_rope_index` takes it **positionally**:

```python
mm = (tokens == IMAGE_TOKEN_ID).int()
ref = hf(input_ids=tokens, pixel_values=patches, image_grid_thw=grid, mm_token_type_ids=mm).logits
hf_pos, _ = hf.model.get_rope_index(tokens, mm, image_grid_thw=grid)   # compare to your host positions
```

Run scratch scripts from the code root as `PYTHONPATH=. python scratch/parity.py`, and start
them with `import torch` first (avoids a torchtitan circular import).
