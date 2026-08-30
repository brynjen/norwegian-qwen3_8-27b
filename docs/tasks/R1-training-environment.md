# R1 — Build and prove the training environment

*Influences: everything downstream.*

## Goal

A dedicated venv on the gpu-box that can train Qwen3.8-27B, with the Gated DeltaNet kernels
**proven active** rather than assumed.

## Constraints

- Isolated at `~/.venvs/nbqwen`. `~/.venvs/vllm` and `~/.venvs/vllm-omni` must keep working —
  they serve the user's other workloads.
- Unsloth pins `torch<2.12.0`; the box runs torch 2.13. The venv brings its own torch 2.11 +
  cu128/cu129. Driver 595.71.05 / CUDA 13.2 is backward-compatible.
- bf16 only. Unsloth hard-lists `qwen3_5` in `FORCE_FLOAT32` ("Qwen3.5 GDN layers produce NaN grad
  norms in float16 training"). Any fallback stack must enforce the same.

## Probe

The probe must report, and each line must be checked:

1. `torch.__version__`, `torch.version.cuda`
2. `torch.cuda.get_device_capability()` → expect `(12, 0)` for sm_120
3. A bf16 matmul on device completes
4. Triton compiles a trivial kernel
5. `transformers.utils.import_utils.is_flash_linear_attention_available()` → **must be True**
6. `unsloth` and `unsloth_zoo` versions; confirm `qwen3_5` is present in
   `unsloth.models.loader.FLA_MODEL_TYPE_PREFIXES` and in `FORCE_FLOAT32`

## Stop condition

**If (5) is False, stop.** 48 of 64 layers would run an unoptimised pure-PyTorch path, making a
multi-day run's duration unpredictable. Do not proceed on an unmeasured code path. Either fix
kernel enablement or switch to the fallback stack and re-measure.

`unsloth_zoo.temporary_patches.fla_vendor.fla_unavailable_reason()` gives the specific reason when
Unsloth disabled the kernels deliberately — read it before diagnosing torch/triton versions, since
Unsloth disables them on some GPU/Triton combinations that otherwise meet the minimums.

## Fallback

transformers 5.15 + peft + trl on the existing torch 2.13. transformers has full native `qwen3_5`
support (`Qwen3_5ForConditionalGeneration`, `Qwen3_5TextConfig`, `Qwen3_5VisionConfig` all present
on the box). Slower and more VRAM-hungry, no Unsloth memory optimisations, but no third-party pin
risk and full control over LoRA targeting. Record the decision either way.

## Done when

The probe script runs clean and its output is archived alongside the run configuration.
