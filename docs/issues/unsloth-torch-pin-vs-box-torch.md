# Unsloth pins torch<2.12 while the gpu-box runs torch 2.13

## The constraint

`unsloth` (2026.8.22) declares `torch<2.12.0,>=2.4.0`. The gpu-box's existing venvs
(`~/.venvs/vllm`, `~/.venvs/vllm-omni`) run **torch 2.13.0+cu130** against driver 595.71.05 /
CUDA 13.2, and those venvs must keep working — they serve the user's other workloads.

## Why this is probably fine

A dedicated venv (`~/.venvs/nbqwen`) brings its own torch 2.11 + cu128/cu129 wheels. The driver is
backward-compatible with older CUDA runtimes, and torch 2.11's cu128 build has sm_120 (Blackwell)
kernels. Nothing is shared between venvs.

## Why it still needs proving

The real risk is not the pin, it is the **Gated DeltaNet Triton kernels**. Unsloth vendors
flash-linear-attention at `unsloth_zoo/_vendored/fla` and lists `qwen3_5` in
`FLA_MODEL_TYPE_PREFIXES`, so no separate install is needed. But its own code documents that the
kernels can be silently disabled — on unsupported platforms, on torch < 2.7 / triton < 3.3, or when
Unsloth deliberately disables them for a known-broken GPU/Triton combination. When that happens
transformers falls back to a pure-PyTorch path for the 48 GDN layers.

That fallback is not a correctness problem; it is a **schedule** problem, and an unpredictable one.
48 of 64 layers running an unoptimised path could make the SFT take days longer than budgeted.

## Resolution

R1 asserts `is_flash_linear_attention_available() == True` on sm_120 as a **stop condition**, not a
warning. If it is False we do not proceed to a multi-day run on an unmeasured code path — we either
fix the kernel enablement or fall back to transformers+peft+trl on torch 2.13 and re-measure.

Also worth confirming in R1: Unsloth hard-lists `qwen3_5` in `FORCE_FLOAT32` because "Qwen3.5 GDN
layers produce NaN grad norms in float16 training". bf16 is therefore mandatory, and any fallback
stack must enforce the same.
