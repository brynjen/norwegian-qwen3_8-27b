# Full-parameter CPT exceeds the hardware — LoRA-CPT is the path

Continued pretraining is wanted, and the data for it is ready (541.87 GB, see
[[../data_sources]]). **Full-parameter CPT is not runnable on this machine**, and neither the
external SSD nor host-RAM offloading changes that. This records why, so the decision is not
re-litigated later.

## Memory

Qwen3.8-27B is 27.8B parameters. Where the bytes must live during a full fine-tune:

| Config | bf16 W | fp32 master | Optim states | bf16 grads | **Total** |
|---|---:|---:|---:|---:|---:|
| AdamW fp32 (standard) | 55.6 | 111.2 | 222.4 | 55.6 | **444.8** |
| 8-bit Adam + fp32 master | 55.6 | 111.2 | 55.6 | 55.6 | **278.0** |
| 8-bit Adam, no fp32 master | 55.6 | – | 55.6 | 55.6 | **166.8** |

All figures **before activations**, which are tens of GB at any useful CPT sequence length.

| Budget | GB |
|---|---:|
| VRAM only | 96.0 |
| VRAM + 64 GB host RAM | 160.0 |

The 166.8 GB row is short even against 160 GB — and it is a config we specifically must not use
here: Unsloth hard-lists `qwen3_5` in `FORCE_FLOAT32` because *"Qwen3.5 GDN layers produce NaN grad
norms in float16 training"*. Dropping fp32 master weights on this architecture invites exactly that
failure. The config we would actually want is the 278 GB row, which is 1.7x over even with RAM
offload.

## Why NVMe offload does not rescue it

ZeRO-Infinity can offload optimizer state and parameters to NVMe, making capacity effectively
unbounded. Capacity was never the binding constraint — **bandwidth is**:

| Tier | Bandwidth | Time to stream 8 bytes/param, per optimizer step |
|---|---:|---:|
| HBM (on-card) | ~1800 GB/s | 0.12 s |
| PCIe 5.0 x16 to host RAM | ~63 GB/s | 3.53 s |
| PCIe 5.0 NVMe | ~12 GB/s | **18.53 s** |

That cost is paid every optimizer step, across tens of thousands of steps, and 8 bytes/param is a
conservative estimate of real ZeRO-Infinity traffic. A run that should take days takes months — on a
card the user also needs for other work.

## Why LoRA-CPT is the right answer, not a consolation

Two independent reasons:

1. **It fits and runs at full speed.** Same memory profile as the planned SFT LoRA, entirely on-card,
   no offload. It can consume the full 541.87 GB corpus.
2. **It forgets far less.** The stated goal is Norwegian-first *while preserving* English, coding,
   reasoning, function calling and vision. Full-parameter CPT on Norwegian text is the single most
   effective way to destroy all of those. LoRA constrains the update and preserves the base
   behaviour — which is the property we actually want.

The honest cost: LoRA has limited capacity for absorbing genuinely *new knowledge*; it is strongest
on style, register and behaviour. Mitigations for the CPT stage specifically:

- **Higher rank than the SFT run** — r=128–256 rather than 32. Rank is the capacity knob, and CPT is
  the stage that needs it.
- **Include the embedding and LM head** in the trainable set. Norwegian token statistics differ from
  the base model's mix, and this is where that is represented.
- Target all three module families as established in [[../bugs/lora-targets-miss-gated-deltanet-layers]] —
  including the 48 `linear_attn` layers, which is exactly the defect that would otherwise silently
  freeze three-quarters of the model.

## If full CPT is genuinely required

It needs different hardware, not a different configuration: multi-GPU (4x 96 GB would do it
comfortably with ZeRO-3), rented compute for the CPT stage only, or a smaller base model. That is a
procurement decision, not a tuning decision.
