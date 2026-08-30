# MTP head: not adaptable, but at risk of being dropped on merge

**Corrects an earlier entry in this file.** The original concern — that PEFT suffix matching would
leak LoRA adapters onto `mtp.layers.0.self_attn.q_proj` and friends — was tested and is **wrong**.
The real risk runs in the opposite direction.

## What was tested

Built the module tree from config on a meta device (`scripts/r2_lora_target_check.py` and a
follow-up probe) and enumerated every module transformers instantiates:

```
top-level children: ['model', 'lm_head']
modules matching "mtp": []          <- none
mtp_num_hidden_layers in config: 1  <- but nothing is built for it
```

`Qwen3_5ForConditionalGeneration` **does not instantiate an MTP head at all**. The 15 `mtp.*`
tensors exist in the checkpoint and are consumed by vLLM for speculative decoding, but transformers
ignores them entirely. There is therefore nothing for LoRA to leak onto, and the report's target
list is not at fault here.

The empirical check confirmed **0 modules matched outside the decoder** for the report's target
list. The vision tower is likewise safe by construction — its 110 Linear modules are named
`visual.blocks.N.attn.qkv`, `attn.proj`, `mlp.linear_fc1/2` and `visual.merger.linear_fc1/2`, none
of which match any target string. The report's "vision stays frozen" claim holds.

## The actual risk

Because transformers never loads `mtp.*`, a naive save writes only what transformers holds — and the
merged model would **silently lose its MTP head**. That breaks Fase 5's speculative decoding
(`--speculative-config '{"method":"mtp","num_speculative_tokens":1}'`), which the report presents as
a production setting and which the Blackwell guide measured at ~73% draft acceptance.

There is reason to expect this works anyway: Unsloth merges by **copying the base shards to the
output directory and overwriting tensors in place**, so tensors it does not touch — including
`mtp.*` — should pass through unchanged. That is a prediction from reading
`unsloth_zoo/saving_utils.py`, not a verified fact.

## Fix

Nothing to change in the LoRA config. Instead, verify after merge:

- [ ] the merged checkpoint still contains all **15** `mtp.*` tensors
- [ ] their values are **bit-identical** to the base model's (they must not have been trained)
- [ ] vLLM starts with `--speculative-config '{"method":"mtp",...}'` against the merged model

Assigned to R3 ([[../tasks/R3-capacity-budget]]) alongside the other merge verification.

## Keep

The report's instruction to hold `re:.*mtp.*` in the FP8 ignore list is still correct and should be
kept — the head must stay bf16 whether or not we adapt it.
