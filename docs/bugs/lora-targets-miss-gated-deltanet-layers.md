# LoRA target_modules miss 48 of 64 layers

**Severity: critical.** This is the single most dangerous defect found. The run would complete,
the loss would fall, and three-quarters of the token-mixing layers would be untouched.

## Where

`docs/resarch_fine_tune_norwegian_qwen3_8_27b.md`, Fase 2 training config:

```python
target_modules=["q_proj","k_proj","v_proj","o_proj",
                "gate_proj","up_proj","down_proj"],
```

## What is wrong

Qwen3.8-27B is a **hybrid** architecture. Of its 64 language layers, only 16 are `full_attention`;
the other 48 are `linear_attention` (Gated DeltaNet). Verified from
`config.json:text_config.layer_types` and the safetensors weight map:

| Family | Layers | Module names |
|---|---|---|
| `self_attn` | **16** | `q_proj` `[12288,5120]`, `k_proj` `[1024,5120]`, `v_proj`, `o_proj` `[5120,6144]` |
| `linear_attn` | **48** | `in_proj_qkv` `[10240,5120]`, `in_proj_z` `[6144,5120]`, `out_proj` `[5120,6144]`, plus `in_proj_a`/`in_proj_b` `[48,5120]`, `conv1d`, `A_log`, `dt_bias` |
| `mlp` | **64** | `gate_proj` `[17408,5120]`, `up_proj`, `down_proj` |

`q_proj`/`k_proj`/`v_proj`/`o_proj` simply **do not exist** in the 48 GDN layers. The config as
written adapts attention in 16/64 layers and MLPs in 64/64.

## Fix

Target all three families explicitly:

- `self_attn`: `q_proj`, `k_proj`, `v_proj`, `o_proj`
- `linear_attn`: `in_proj_qkv`, `in_proj_z`, `out_proj`
- `mlp`: `gate_proj`, `up_proj`, `down_proj`

Deliberately **excluded**: `in_proj_a` and `in_proj_b` (48×5120 per-head decay/beta gates — too
small for a rank-32 update to be meaningful, and load-bearing for GDN state dynamics), `conv1d`,
`A_log`, `dt_bias` (not Linear layers), and everything in [[mtp-head-dropped-on-merge]].

## Measured impact

Verified empirically on a meta-device build of the real config (`scripts/r2_lora_target_check.py`):

| | report config | corrected config |
|---|---|---|
| adapted Linear modules | 256 | **400** |
| layers with token-mixing adaptation | **16 / 64** | 64 / 64 |
| `linear_attn` layers adapted | **0 / 48** | 48 / 48 |

144 GDN projections — every token-mixing weight in 48 of 64 layers — would stay frozen.

**Why this is invisible at train time:** both configs adapt the MLPs in all 64 layers, so every
layer is still learning something and the loss curve looks entirely normal. Nothing in the training
output would reveal that three-quarters of the model mixes tokens with frozen projections.

## Verification

R2 asserts adapted-layer counts of exactly **16 / 48 / 64** before any training starts. Already
passing on the meta-device check; re-asserted against the real loaded model once the GPU is free.
