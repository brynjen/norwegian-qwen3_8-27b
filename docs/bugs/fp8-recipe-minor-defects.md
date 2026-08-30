# FP8 recipe: unnecessary calibration and a dead ignore rule

**Severity: low.** Neither breaks the output; both waste effort and signal a copied recipe.

## Where

`docs/resarch_fine_tune_norwegian_qwen3_8_27b.md`, Fase 5 FP8 recipe.

## 1. FP8_DYNAMIC needs no calibration data

The report instructs:

> Kalibrer på ~512-sample flerkilde-miks (1024 tokens hver), inkludert norsk tekst.

`FP8_DYNAMIC` is W8A8 with **static per-tensor weight scales and dynamic per-token activation
scales**. Weight scales are computed directly from the weights; activation scales are computed at
runtime per token. No forward passes over calibration data are involved. llm-compressor's own
`quantization_w8a8_fp8` example is a three-step script — load, `oneshot(model, recipe)`, evaluate —
with no calibration dataset.

Calibration **is** required if we take the optional NVFP4 path, which the report also describes.
Keep the calibration mix specification, but attach it to NVFP4 only.

## 2. `re:.*mlp.gate$` matches nothing

The ignore list contains `"re:.*mlp.gate$"`, which targets an MoE router. Qwen3.8-27B is **dense** —
every layer has a plain `mlp.gate_proj`/`up_proj`/`down_proj` and there is no `mlp.gate` module
anywhere in the 1199-tensor weight map. The rule is inert.

Harmless, but worth recording: together with the calibration instruction it indicates the recipe was
adapted from an MoE model, so the rest of the ignore list deserves checking against the real module
names rather than trusted. The substantive entries (`self_attn`, `linear_attn`, `visual`, `mtp`,
`lm_head`) do all match real modules, and the reasoning behind them is sound — see
[[../tasks/R3-capacity-budget]].
