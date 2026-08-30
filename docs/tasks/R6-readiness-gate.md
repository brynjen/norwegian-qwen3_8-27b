# R6 — Go/no-go gate

*Influences: whether we start the run at all.*

The SFT is a single attempt. Training starts only when **every** line below is green, checked by
execution rather than by assertion. Any red line is a stop, not a caveat.

> Status key: `[x]` verified by execution, `[ ]` outstanding, `[~]` partially verified.
> Items marked GPU need the card freed ([[../issues/gpu-must-be-exclusively-freed]]).

## Environment — **complete**

- [x] `is_flash_linear_attention_available() == True` on sm_120 — **stop condition cleared**
      ([[R1-training-environment]]). Gated DeltaNet Triton kernels are active.
- [x] Chosen stack: **Unsloth 2026.8.22** + unsloth_zoo 2026.8.16 + transformers 5.5.0 + trl 0.24.0,
      on torch 2.11.0+cu129 / triton 3.6.0, venv `~/.venvs/nbqwen`. transformers 5.5.0 is Unsloth's
      own declared ceiling (`<=5.5.0`) and ships full `qwen3_5` modeling, so the pairing is
      intentional. Fallback not needed.
- [x] bf16 enforced — `qwen3_5` is in Unsloth's `FORCE_FLOAT32`; sm_120 present in
      `torch.cuda.get_arch_list()`; bf16 matmul verified on device.

All 10 checks in `scripts/r1_env_probe.py` pass.

## Model and adapters — **targeting verified, load outstanding**

Verified on a meta-device build of the real config (`scripts/r2_lora_target_check.py`), which needs
no weights and no free GPU:

- [x] Adapted layer counts assert exactly **16 self_attn / 48 linear_attn / 64 mlp**
- [x] Union of adapted decoder layers == all 64
- [x] **0** modules matching `visual.*` (its Linears are `attn.qkv` / `mlp.linear_fc1|2` — no name collision)
- [x] **0** modules matching `mtp.*` (transformers does not instantiate an MTP head at all)
- [x] `in_proj_a` / `in_proj_b` excluded
- [x] Defect quantified: report config adapts 256 modules and gives token-mixing adaptation to
      **16/64** layers; corrected adapts 400 and covers **64/64**. 144 GDN projections recovered.
- [ ] **GPU** Model loads bf16 via `FastVisionModel`; dummy forward passes
- [ ] **GPU** Adapters attach to the real model with the same counts (Unsloth's `peft_utils`
      intersects an explicit list with its own regex — the working form must be confirmed live)
- [ ] **GPU** Trainable-parameter count recorded and frozen as the reference value

## Capacity

- [ ] **GPU** Peak VRAM measured at the chosen sequence length and batch size, with headroom
      ([[R3-capacity-budget]])
- [ ] **GPU** Merge path confirmed feasible within host RAM
- [ ] **GPU** FP8 path confirmed (no calibration data required)
- [ ] **GPU** Merged model retains all 15 `mtp.*` tensors, bit-identical to base
      ([[../bugs/mtp-head-dropped-on-merge]])
- [~] Disk budget: 270 GB free, ~185 GB projected. Holding; re-check as downloads land.
- [ ] GPU exclusively available ([[../issues/gpu-must-be-exclusively-freed]])

## Data

- [x] Licence manifest complete — `docs/license_manifest.csv`, 26 rows, every included dataset has
      a verbatim licence quote ([[R4-data-readiness]])
- [x] Every rejected dataset recorded with its reason (9 excluded, 1 blocked on user action)
- [x] No NC / SA / ND / flow-down licensed data in the included set
- [x] smoltalk2 restricted to the 7 named Apache subsets; whole-repo pull explicitly ruled out
- [~] Norwegian SFT volume **measured: 53,942 rows**, only 2,000 of clean provenance. Whether that
      is *sufficient* is the open question — see [[../issues/no-license-clean-norwegian-sft-corpus]]
- [ ] NB / Mímir enquiries sent and answered
- [ ] `norwegian-alpaca` sampled for quality; in/out decided on evidence
- [x] Function-calling volume settled: **133,617 in-track rows**; xlam evaluated and declined
- [ ] Mixture re-derived against real counts, with a stated token budget
- [ ] Magpie pipeline tested end-to-end, including quality/dedup filter and Nynorsk coverage

## Evaluation

- [ ] **GPU** Base-model baseline archived and reproducible ([[R5-eval-baseline]])
- [ ] **GPU** `nb-global-mmlu` scored on the base model
- [ ] **GPU** Norwegian chat, function-calling and coding sets captured
- [ ] **GPU** **Vision smoke set captured on the base model** — irrecoverable once training starts

## Sign-off

- [ ] Reviewed with the user
- [ ] Open items in [[../ISSUES]] either closed or consciously accepted

**No training is started in Step 1.** Passing this gate is what unlocks goal (2).
