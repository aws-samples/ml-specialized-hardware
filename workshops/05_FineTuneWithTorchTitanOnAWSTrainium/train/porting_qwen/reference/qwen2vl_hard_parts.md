<!-- Copyright (c) 2026 Amazon.com and Affiliates. -->
<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Qwen2-VL hardest parts — the two RoPE kernels, given

**You write the whole `train/qwen2vl/` port yourself.** This file hands you *only* the two
pieces that are both **hard to get right and silent when wrong** — the M-RoPE numerics — so
you don't lose an hour to a bug that still produces the right tensor *shape*. Everything else
(the vision tower, the state-dict adapter, the decoder, the Neuron-gap wiring, the dataloader)
you build from the HF reference, the `smolvlm2` template, and
`torchtitan_contract_snippets.md`.

Why only these two: a wrong M-RoPE channel split or a wrong position-id grid **runs fine and
barely moves the loss** — the full-VLM argmax silently drifts and nothing points you at the
cause. Every other mistake fails loudly (a key doesn't load, a shape mismatches, the compiler
rejects it). So these are the ones worth handing over.

---

## 1. Contiguous-chunk M-RoPE (`rope.py`)

Qwen2-VL rotates each head with three position streams (temporal/height/width) taken from
**contiguous** slices of the head dim — `mrope_section * 2` chunks, chunk `i` reads stream
`i % 3`. This is **not** torchtitan's `qwen3_5.MRoPE` (which interleaves with stride 3 — wrong
channels, weights won't transfer). Everything else is plain `CosSinRoPE`, so subclass it and
override only `_reshape_cache`:

```python
from torchtitan.models.common.rope import _maybe_check_max_pos, CosSinRoPE

class MRoPE(CosSinRoPE):
    @dataclass(kw_only=True, slots=True)
    class Config(CosSinRoPE.Config):
        mrope_section: list[int] = field(default_factory=lambda: [16, 24, 24])

    def _reshape_cache(self, query, positions=None):
        # 3D (batch, seq, 3) positions -> M-RoPE; 2D/None -> plain CosSinRoPE.
        if positions is not None and positions.ndim == 3:
            return self._compute_mrope_cache(positions)
        return super()._reshape_cache(query, positions)

    def _compute_mrope_cache(self, position_ids):
        cfg = self.config
        rope_cache = self.cache                       # (max_pos, head_dim*2) == cat[cos, sin]
        head_dim = rope_cache.shape[-1] // 2
        cos_cache, sin_cache = rope_cache[:, :head_dim], rope_cache[:, head_dim:]
        _maybe_check_max_pos(position_ids, max_valid_pos=rope_cache.shape[0] - 1)
        pos = position_ids.long()

        cos_by_dim = [cos_cache[pos[..., d]] for d in range(3)]   # each (b, s, head_dim)
        sin_by_dim = [sin_cache[pos[..., d]] for d in range(3)]

        sections = list(cfg.mrope_section) * 2        # the *2 is the rotate-half duplication
        cos_chunks, sin_chunks, start = [], [], 0
        for i, width in enumerate(sections):
            sl = slice(start, start + width)
            cos_chunks.append(cos_by_dim[i % 3][..., sl])   # span i reads stream i % 3
            sin_chunks.append(sin_by_dim[i % 3][..., sl])
            start += width
        mrope_cos, mrope_sin = torch.cat(cos_chunks, -1), torch.cat(sin_chunks, -1)
        return torch.cat([mrope_cos, mrope_sin], dim=-1).unsqueeze(2)  # (b, s, 1, head_dim*2)
```

Build the config with `dim = head_dim` (not the model dim), `scaling="none"`,
`mrope_section=(16,24,24)`; assert `sum(mrope_section)*2 == dim`.

---

## 2. Host 3-D positions — `get_rope_index` (`positions.py`)

Text tokens share one 1-D position; image tokens get separate T/H/W streams from the patch
grid. Computing this on-device needs host syncs to find the image offsets, so build it **on
the host in the dataloader** and ship `(batch, seq, 3)` in the batch (the decoder's `MRoPE`
consumes it as `positions`). This reproduces HF `Qwen2VLModel.get_rope_index` for the
single-image / text-only case:

```python
def build_mrope_positions(input_ids, *, image_token_id, grid_h, grid_w, spatial_merge_size):
    """Return (seq, 3) T/H/W position ids for one unpadded sequence."""
    ids = input_ids.tolist()
    seq = len(ids)
    out = torch.zeros(3, seq, dtype=torch.long)
    gh, gw = grid_h // spatial_merge_size, grid_w // spatial_merge_size
    merged = gh * gw
    cur, j = 0, 0
    while j < seq:
        if ids[j] == image_token_id:                      # an image block of `merged` tokens
            out[0, j:j+merged] = cur                       # temporal: constant = block start
            out[1, j:j+merged] = torch.arange(gh).view(gh,1).expand(gh,gw).reshape(-1) + cur
            out[2, j:j+merged] = torch.arange(gw).view(1,gw).expand(gh,gw).reshape(-1) + cur
            cur += max(gh, gw)                             # resume offset AFTER the block
            j += merged
        else:                                              # text token: advance all 3 streams
            out[:, j] = cur
            cur += 1
            j += 1
    return out.permute(1, 0).contiguous()                  # (seq, 3)
```

The two silent traps this kills: the **H/W row-major grid order** (must match the collator's
merge-block patch order) and the **`cur += max(gh, gw)` resume offset** after the image block.
Verify end-to-end by asserting your `(seq,3)` equals HF `get_rope_index` on one image sample —
that's milestone 3's full-VLM argmax check.
