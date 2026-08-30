# FastLanguageModel is the wrong loader for Qwen3.8-27B

**Severity: medium.** Fails or mis-loads at the very first step, so it surfaces early — but the
report's stated success criterion would have us testing the wrong call.

## Where

`docs/resarch_fine_tune_norwegian_qwen3_8_27b.md`, Fase 0 success criterion F0:

```python
FastLanguageModel.from_pretrained("unsloth/Qwen3.8-27B", load_in_4bit=False, dtype=torch.bfloat16)
```

## What is wrong

Qwen3.8-27B's architecture is `Qwen3_5ForConditionalGeneration` and its config carries a
`vision_config`. Unsloth's loader (`unsloth/models/loader.py`) classifies exactly this as a VLM:

```python
is_vlm = any(x.endswith("ForConditionalGeneration") for x in architectures)
is_vlm = is_vlm or hasattr(model_config, "vision_config")
```

When a text-only load is requested for such a model, Unsloth checks `_is_family_text_decoder()` and
its own comment states the constraint plainly:

> Skip the vision tower only for families with their own text decoder (Gemma 3); others would load
> random weights, so keep the full model (use FastVisionModel).

Qwen3.5/3.8 has no separate standalone text-decoder checkpoint, so it falls in the "others" branch.

## Fix

Load with `FastVisionModel` (or the generic `FastModel`), keeping the vision tower resident and
frozen. This does not change the training strategy — we still train text-only with `visual.*`
un-adapted, exactly as the report intends. It only changes which loader class gets us there.

This also matters downstream: the merged model must retain the vision tower for the Fase 3
vision smoke tests and for vLLM to serve images.

## Verification

R2 loads via `FastVisionModel` in bf16 and runs a dummy forward.
