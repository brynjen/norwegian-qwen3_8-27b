# R3 — Capacity budget

*Influences: whether the SFT runs to completion, and whether merge/quantisation are reachable.*

## VRAM — the real constraint

Measure, do not estimate. With the card exclusively free:

- bf16 weights resident: ~56 GB of 96 GB
- `use_gradient_checkpointing = "unsloth"`
- Sweep `max_seq_length` and per-device batch / grad-accum; record **peak** allocated and reserved

Two architecture-specific memory consumers that a plain transformer budget would miss:

- `mamba_ssm_dtype: float32` — the Gated DeltaNet recurrent state runs in fp32, not bf16, across
  48 of 64 layers.
- The MTP head allocates its own scratch.

Choose the operating point with headroom, not at the edge. An OOM 30 hours into a no-do-over run is
the worst outcome available.

## Merge and quantise — verify, do not mitigate

Source reading says both are already safe on 60 GB host RAM. Confirm empirically:

- **Merge:** Unsloth's `_active_merge_device()` selects CUDA and `_merge_and_overwrite_lora`
  memory-maps each of the 18 shards, merging per-tensor on GPU. The full 56 GB is never resident in
  host RAM. It works by copying the base shards to the output directory and overwriting in place —
  so the cost is *disk* (a second 56 GB), not RAM.
- **FP8:** `FP8_DYNAMIC` needs no calibration data at all
  ([[../bugs/fp8-recipe-minor-defects]]), so there are no calibration forward passes to hold memory.

**MTP preservation.** transformers never loads the checkpoint's 15 `mtp.*` tensors, so confirm the
merged model still contains them, bit-identical to the base, and that vLLM starts with
`--speculative-config '{"method":"mtp",...}'` against it. See [[../bugs/mtp-head-dropped-on-merge]].

The report's FP8 ignore list is sound and worth keeping for the right reasons: `self_attn` stays
bf16 because `attn_output_gate: true` fuses a multiplicative per-head gate into `q_proj` (making it
`[12288, 5120]` rather than `[6144, 5120]`), and quantisation error on a multiplicative gate behaves
worse than on an additive projection. It costs little because only 16 of 64 layers have `self_attn`
at all. `linear_attn` stays bf16 because quantising GDN recurrent projections degrades this
architecture. The MLPs supply nearly all the compression.

## Disk

Budget against **270 GB free**:

| Item | GB |
|---|---|
| base model (bf16) | 56 |
| merged model (bf16) | 56 |
| FP8 export | 28 |
| OpenThoughts3-1.2M | 28 |
| smoltalk2 (named Apache subsets only) | ~10 |
| Norwegian + small sets | ~3 |
| adapters / checkpoints | ~2 |
| **total** | **~185** |

~85 GB margin. Continued pretraining is dropped, so HPLT's 91 GB is off the books. Re-check as work
proceeds and flag early if it drifts. Optional headroom exists in the HF cache
(`krea--Krea-2-Turbo` 58 GB, `Huihui-Qwen3.8-27B-abliterated-NVFP4` 38 GB) but Krea-2 is in active
use — the user's call, and not required.

## Done when

Peak VRAM and peak RSS are recorded for the chosen operating point, and the merge + FP8 path is
confirmed feasible.
