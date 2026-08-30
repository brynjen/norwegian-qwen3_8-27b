# R2 — Model load and LoRA attachment smoke test

*Influences: correctness of the entire SFT. This is the highest-value check in readiness.*

Requires the GPU freed ([[../issues/gpu-must-be-exclusively-freed]]).

## Why this task exists

Two of the report's defects — [[../bugs/lora-targets-miss-gated-deltanet-layers]] and
[[../bugs/mtp-head-dropped-on-merge]] — are **invisible at train time**. The loss falls, the
throughput looks right, and the model is quietly wrong. With one shot at the SFT, the only defence
is to assert on the adapted-module list before training, not to infer it from training behaviour.

## Load

```
FastVisionModel.from_pretrained("unsloth/Qwen3.8-27B",
                                load_in_4bit = False,
                                dtype        = torch.bfloat16)
```

`FastVisionModel`, not `FastLanguageModel` — see [[../bugs/wrong-unsloth-loader-entry-point]].
The vision tower stays resident and frozen; we still train text-only. Run a dummy forward on one
short sequence to confirm the graph executes.

## Attach LoRA

Target all three module families:

| Family | Modules | Expected layers |
|---|---|---|
| `self_attn` | `q_proj`, `k_proj`, `v_proj`, `o_proj` | **16** |
| `linear_attn` | `in_proj_qkv`, `in_proj_z`, `out_proj` | **48** |
| `mlp` | `gate_proj`, `up_proj`, `down_proj` | **64** |

Deliberately **not** adapted, and each for a reason:

- `in_proj_a`, `in_proj_b` — `[48, 5120]` per-head decay/beta gates. Too small for a rank-32 update
  to mean anything, and load-bearing for GDN recurrent state dynamics.
- `conv1d`, `A_log`, `dt_bias` — not Linear layers.
- `visual.*` — frozen vision tower, per the report's strategy.
- `mtp.*` — transformers does not instantiate an MTP head at all, so this exclusion is defensive
  only. The real MTP concern is at merge time, not here: [[../bugs/mtp-head-dropped-on-merge]].

Note that Unsloth's `peft_utils` **intersects** an explicit `target_modules` list with its own
generated regex (it wraps each leaf as `(?:.*\.)?<name>`). A plain list may therefore need to be an
anchored regex, or paired with PEFT's `exclude_modules`, to keep `mtp.*` out while keeping all 64
decoder layers in. Establish the working form **empirically** and record it — do not assume.

## Part 1 — done, on a meta device

The targeting logic does not need weights or a free GPU. `scripts/r2_lora_target_check.py` builds
the module tree from config on a meta device and enumerates exactly what each target spec matches.
**All eight assertions pass**, and the defect is quantified: the report's list adapts 256 modules
and gives token-mixing adaptation to 16/64 layers; the corrected list adapts 400 and covers 64/64.

Part 2 (real bf16 load, dummy forward, adapters attached to the actual model) still needs the GPU.

## Assertions

Hard-fail the script on any of these:

- [ ] `self_attn` adapted layer count == 16
- [ ] `linear_attn` adapted layer count == 48
- [ ] `mlp` adapted layer count == 64
- [ ] union of adapted decoder layer indices == all 64
- [ ] count of trainable modules matching `visual.*` == 0
- [ ] count of trainable modules matching `mtp.*` == 0
- [ ] no trainable module matches `in_proj_a`, `in_proj_b`, `conv1d`, `A_log`, `dt_bias`

Then print the total trainable-parameter count and **freeze it as the reference value**. Any later
config change that moves this number is a change to what the model learns and must be deliberate.

## Done when

The assertion script passes and its full output — including the adapted-module listing and the
trainable-parameter count — is archived with the run configuration.
