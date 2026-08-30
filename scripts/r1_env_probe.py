"""R1 environment probe — see docs/tasks/R1-training-environment.md

Proves the training environment is usable BEFORE committing to a multi-day run.
Exit code 0 = all checks pass. Non-zero = do not proceed.

The load-bearing check is FLA: if the Gated DeltaNet Triton kernels are not active,
48 of Qwen3.8-27B's 64 layers fall back to pure PyTorch and the run duration becomes
unpredictable. That is a stop condition, not a warning.
"""
import sys

results = []


def check(name, fn, required=True):
    try:
        ok, detail = fn()
    except Exception as e:
        ok, detail = False, f"{type(e).__name__}: {e}"
    results.append((name, ok, detail, required))
    flag = "PASS" if ok else ("FAIL" if required else "WARN")
    print(f"[{flag}] {name}: {detail}")
    return ok


def torch_version():
    import torch
    return True, f"torch {torch.__version__}, cuda {torch.version.cuda}"


def torch_pin():
    import torch
    from packaging.version import Version
    v = Version(torch.__version__.split("+")[0])
    return v < Version("2.12.0"), f"{v} (unsloth requires <2.12.0)"


def device_capability():
    import torch
    if not torch.cuda.is_available():
        return False, "CUDA not available"
    cap = torch.cuda.get_device_capability()
    name = torch.cuda.get_device_name(0)
    return cap == (12, 0), f"{name}, sm_{cap[0]}{cap[1]} (expect sm_120)"


def arch_list():
    import torch
    arches = torch.cuda.get_arch_list()
    return "sm_120" in arches, f"{arches}"


def bf16_matmul():
    import torch
    a = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
    c = (a @ a).float()
    return torch.isfinite(c).all().item(), f"512x512 bf16 matmul finite, mean={c.mean():.4f}"


def triton_compiles():
    import torch, triton, triton.language as tl

    @triton.jit
    def _add(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask) +
                 tl.load(y_ptr + offs, mask=mask), mask=mask)

    n = 1024
    x = torch.ones(n, device="cuda")
    y = torch.ones(n, device="cuda")
    out = torch.empty_like(x)
    _add[(1,)](x, y, out, n, BLOCK=1024)
    return bool((out == 2).all()), f"triton {triton.__version__}, kernel output correct"


def fla_available():
    from transformers.utils.import_utils import is_flash_linear_attention_available
    ok = is_flash_linear_attention_available()
    detail = "Gated DeltaNet Triton kernels ACTIVE" if ok else "NOT active"
    if not ok:
        try:
            from unsloth_zoo.temporary_patches.fla_vendor import fla_unavailable_reason
            detail += f" -- reason: {fla_unavailable_reason()}"
        except Exception as e:
            detail += f" -- reason unavailable ({type(e).__name__})"
    return ok, detail


def unsloth_registry():
    import unsloth
    from unsloth.models.loader import FLA_MODEL_TYPE_PREFIXES, FORCE_FLOAT32
    import unsloth_zoo
    in_fla = "qwen3_5" in FLA_MODEL_TYPE_PREFIXES
    in_f32 = any("qwen3_5" in e for e in FORCE_FLOAT32)
    return in_fla and in_f32, (
        f"unsloth {unsloth.__version__}, unsloth_zoo {unsloth_zoo.__version__}; "
        f"qwen3_5 in FLA={in_fla}, in FORCE_FLOAT32={in_f32}"
    )


def transformers_qwen35():
    import transformers
    from transformers.models.auto.modeling_auto import MODEL_MAPPING_NAMES
    has = "qwen3_5" in MODEL_MAPPING_NAMES
    return has, f"transformers {transformers.__version__}, qwen3_5 registered={has}"


def config_loads():
    from transformers import AutoConfig
    c = AutoConfig.from_pretrained("unsloth/Qwen3.8-27B")
    t = c.text_config
    lt = t.layer_types
    linear = sum(1 for x in lt if x == "linear_attention")
    full = sum(1 for x in lt if x == "full_attention")
    ok = (c.architectures == ["Qwen3_5ForConditionalGeneration"]
          and len(lt) == 64 and linear == 48 and full == 16)
    return ok, (f"{c.architectures[0]}, {len(lt)} layers = {linear} linear_attention "
                f"+ {full} full_attention, attn_output_gate={t.attn_output_gate}")


print("=" * 78)
print("R1 ENVIRONMENT PROBE -- Norwegian Qwen3.8-27B")
print("=" * 78)

check("torch version", torch_version)
check("torch < 2.12 (unsloth pin)", torch_pin)
check("device capability sm_120", device_capability)
check("torch built with sm_120", arch_list)
check("bf16 matmul on device", bf16_matmul)
check("triton compiles", triton_compiles)
check("transformers qwen3_5 support", transformers_qwen35)
check("unsloth qwen3_5 registry", unsloth_registry)
check("model config loads + arch matches", config_loads)
check("FLA kernels active (STOP CONDITION)", fla_available)

print("=" * 78)
failed = [n for n, ok, _, req in results if not ok and req]
if failed:
    print(f"RESULT: {len(failed)} REQUIRED CHECK(S) FAILED -- DO NOT PROCEED")
    for n in failed:
        print(f"  - {n}")
    sys.exit(1)
print(f"RESULT: all {len(results)} checks passed. Environment is ready.")
