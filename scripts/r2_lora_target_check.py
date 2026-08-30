"""R2 (part 1) — LoRA target verification on a meta-device model.

See docs/tasks/R2-model-load-and-lora-assertion.md and
docs/bugs/lora-targets-miss-gated-deltanet-layers.md

Builds Qwen3.8-27B's module tree from config with NO weights (meta device), so this
runs on a busy GPU or no GPU at all. It answers the question that matters:
which modules would a given target spec actually adapt?

Contrasts the research report's target list against the corrected one.
"""
import re, sys, collections
import torch
from transformers import AutoConfig, AutoModelForImageTextToText
from accelerate import init_empty_weights

MODEL = "unsloth/Qwen3.8-27B"

REPORT_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]

CORRECTED_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",
                     "in_proj_qkv", "in_proj_z", "out_proj",
                     "gate_proj", "up_proj", "down_proj"]
CORRECTED_EXCLUDE = r"^(mtp\.|model\.visual\.)"

print("Building module tree from config (meta device, no weights)...")
cfg = AutoConfig.from_pretrained(MODEL)
with init_empty_weights():
    model = AutoModelForImageTextToText.from_config(cfg)

linear_names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
print(f"Total nn.Linear modules: {len(linear_names)}\n")


def peft_match(names, targets, exclude=None):
    """Reproduce PEFT suffix matching: a module matches if its name equals or ends with '.'+target."""
    hit = [n for n in names if any(n == t or n.endswith("." + t) for t in targets)]
    if exclude:
        hit = [n for n in hit if not re.search(exclude, n)]
    return hit


def summarise(label, matched):
    print(f"--- {label} ---")
    print(f"matched modules: {len(matched)}")
    fam = collections.defaultdict(set)
    other = collections.Counter()
    for n in matched:
        m = re.match(r"model\.language_model\.layers\.(\d+)\.(self_attn|linear_attn|mlp)\.", n)
        if m:
            fam[m.group(2)].add(int(m.group(1)))
        else:
            other[re.sub(r"\.\d+\.", ".N.", n)] += 1
    for k in ("self_attn", "linear_attn", "mlp"):
        print(f"  decoder {k:12s}: {len(fam[k]):3d} layers")
    covered = fam["self_attn"] | fam["linear_attn"] | fam["mlp"]
    print(f"  decoder layers covered: {len(covered)}/64")
    if other:
        print("  OUTSIDE the decoder:")
        for k, v in sorted(other.items()):
            print(f"    {v:3d}x  {k}")
    print()
    return fam, covered, other


print("=" * 78)
print("AS WRITTEN IN THE RESEARCH REPORT")
print("=" * 78)
rep = peft_match(linear_names, REPORT_TARGETS)
r_fam, r_cov, r_other = summarise("report target_modules", rep)

print("=" * 78)
print("CORRECTED")
print("=" * 78)
cor = peft_match(linear_names, CORRECTED_TARGETS, CORRECTED_EXCLUDE)
c_fam, c_cov, c_other = summarise("corrected target_modules + exclude", cor)

print("=" * 78)
print("ASSERTIONS")
print("=" * 78)
checks = [
    ("self_attn adapted layers == 16", len(c_fam["self_attn"]) == 16, len(c_fam["self_attn"])),
    ("linear_attn adapted layers == 48", len(c_fam["linear_attn"]) == 48, len(c_fam["linear_attn"])),
    ("mlp adapted layers == 64", len(c_fam["mlp"]) == 64, len(c_fam["mlp"])),
    ("all 64 decoder layers covered", c_cov == set(range(64)), len(c_cov)),
    ("0 modules outside the decoder", len(c_other) == 0, sum(c_other.values())),
    ("0 visual.* adapted", not any("visual" in n for n in cor), sum("visual" in n for n in cor)),
    ("0 mtp.* adapted", not any(n.startswith("mtp.") for n in cor), sum(n.startswith("mtp.") for n in cor)),
    ("in_proj_a/b not adapted", not any(re.search(r"in_proj_[ab]$", n) for n in cor),
     sum(bool(re.search(r"in_proj_[ab]$", n)) for n in cor)),
]
bad = 0
for name, ok, got in checks:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  (got {got})")
    bad += not ok

print("=" * 78)
print("IMPACT OF THE DEFECT")
print("=" * 78)
# Both configs cover all 64 layers via the MLPs. The difference is TOKEN MIXING:
# the report config adapts attention only where self_attn exists.
r_mix = r_fam["self_attn"] | r_fam["linear_attn"]
c_mix = c_fam["self_attn"] | c_fam["linear_attn"]
print("Token-mixing (attention) adaptation:")
print(f"  report config    : {len(r_mix)}/64 layers  (linear_attn {len(r_fam['linear_attn'])}/48)")
print(f"  corrected config : {len(c_mix)}/64 layers  (linear_attn {len(c_fam['linear_attn'])}/48)")
print(f"  -> {len(set(range(64)) - r_mix)} layers would mix tokens with FROZEN projections")
print(f"Module count: corrected {len(cor)} vs report {len(rep)} "
      f"(+{len(cor) - len(rep)} GDN projections)")
print("Note: both configs cover 64/64 layers via the MLPs, which is why this defect is")
print("      invisible in a loss curve -- every layer is still learning something.")
print("=" * 78)
sys.exit(1 if bad else 0)
