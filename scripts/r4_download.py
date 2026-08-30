"""R4 -- download the training data to the gpu-box.

See docs/tasks/R4-data-readiness.md

Groups are downloadable independently:
    python r4_download.py norwegian      # ~0.7 GB
    python r4_download.py english        # ~37 GB
    python r4_download.py seed           # ~16.7 GB (Magpie seed pool)
    python r4_download.py model          # ~56 GB (base model)
    python r4_download.py cpt            # ~542 GB (Norwegian corpora -- NEEDS THE EXTERNAL SSD)
    python r4_download.py all

Two traps this script exists to avoid:
  * HuggingFaceTB/smoltalk2 is 87.7 GB whole-repo with NO top-level licence. Only the 7 named
    Apache-2.0 subsets are pulled, via allow_patterns -- 1.5 GB instead of 87.7 GB.
  * HPLT/HPLT2.0_cleaned (25.5 TB, 171 languages) and HuggingFaceFW/fineweb-2 (multi-TB) must
    never be fetched bare. The "cpt" group always passes a language prefix.

Do NOT run the "cpt" group against the internal disk -- it is ~542 GB against 270 GB free.
Mount the external SSD and point NBQ_DATA at it first.
"""
import sys, os
from huggingface_hub import snapshot_download

DEST = os.environ.get("NBQ_DATA", "/home/brynje/nbqwen-data")

SMOLTALK2_SUBSETS = [
    "aya_dataset_Qwen3_32B_think", "multi_turn_reasoning_if_think",
    "smolagents_toolcalling_traces_think", "smoltalk_everyday_convs_reasoning_Qwen3_32B_think",
    "smoltalk_multilingual8_Qwen3_32B_think", "smoltalk_systemchats_Qwen3_32B_think",
    "table_gpt_Qwen3_32B_think",
]

# (repo_id, repo_type, allow_patterns, approx_GB, note)
GROUPS = {
    "norwegian": [
        ("ltg/norquad",                          "dataset", None, 0.004, "CC0, 4752 extractive QA"),
        ("ltg/nrk_quiz_qa",                      "dataset", None, 0.001, "MIT, 4930 (nn 1330)"),
        ("ltg/noropenbookqa",                    "dataset", None, 0.001, "MIT, 3515 (nn 253)"),
        ("ltg/norcommonsenseqa",                 "dataset", None, 0.001, "MIT, 1093 (nn 95)"),
        ("ltg/nortruthfulqa_mc",                 "dataset", None, 0.001, "MIT, 545 (nn 57)"),
        ("ltg/nortruthfulqa_gen",                "dataset", None, 0.001, "MIT, 471 (nn 125)"),
        ("ltg/norsummarize-instruct",            "dataset", None, 0.001, "MIT, 197 instruction-shaped"),
        ("ltg/norrewrite-instruct",              "dataset", None, 0.001, "MIT, 144 instruction-shaped"),
        ("Sprakbanken/Norwegian_idioms",         "dataset", None, 0.002, "CC0, 8027 idioms"),
        ("hhval/norwegian_qa",                   "dataset", None, 0.002, "Apache 2.0, 1095 native Sprakradet Q&A"),
        ("RuterNorway/OpenOrcaNo-15k",           "dataset", None, 0.016, "MIT, 15000, CoT-style prompts"),
        ("RuterNorway/Fleurs-Alpaca-EN-NO",      "dataset", None, 0.001, "CC-BY-4.0, 1457 translation pairs"),
        ("versae/magpie-qwen3-235B-A22B-bokmaal","dataset", None, 0.008, "Apache 2.0, 2000, Magpie template"),
        # --- rest on "attribution suffices"; licence unresolved, see docs/ISSUES.md ---
        ("mimir-project/mimir-instruction",      "dataset", None, 0.002, "NO LICENCE - 4947 human-authored"),
        ("NbAiLab/nb-smol-smoltalk2",            "dataset", None, 0.464, "NO LICENCE - Norwegian chat, openhermes-derived"),
        ("NbAiLab/norwegian-alpaca",             "dataset", None, 0.123, "NC UPSTREAM (Stanford Alpaca cc-by-nc-4.0)"),
        ("NorGLM/NO-ConvAI2",                    "dataset", None, 0.029, "LICENCE UNKNOWN - MT PersonaChat"),
        ("NorGLM/NO-Multi-QA-Sum",               "dataset", None, 0.002, "cc-by-nc-sa-4.0 - 467 multi-turn + CoT"),
        ("NorGLM/NO-Alpaca-Plus",                "dataset", None, 0.001, "cc-by-nc-sa-4.0"),
    ],
    "english": [
        ("open-thoughts/OpenThoughts3-1.2M",     "dataset", None, 28.19, "Apache 2.0, reasoning (QwQ-32B)"),
        ("nvidia/OpenCodeInstruct",              "dataset", None,  6.86, "CC-BY-4.0, coding"),
        ("glaiveai/glaive-function-calling-v2",  "dataset", None,  0.27, "Apache 2.0, 112960 FC"),
        ("NousResearch/hermes-function-calling-v1","dataset", None, 0.07, "Apache 2.0, 11578 FC"),
        ("ise-uiuc/Magicoder-Evol-Instruct-110K","dataset", None,  0.26, "Apache 2.0, coding"),
        ("ise-uiuc/Magicoder-OSS-Instruct-75K",  "dataset", None,  0.20, "MIT, coding (gpt-3.5 provenance)"),
        ("HuggingFaceTB/smoltalk2", "dataset",
         [f"SFT/{s}*" for s in SMOLTALK2_SUBSETS] + ["README.md"], 1.46,
         "Apache subsets ONLY -- 1.5 GB not 87.7 GB"),
    ],
    "seed": [
        ("danish-foundation-models/norwegian-dynaword", "dataset", ["data/*", "README.md"], 16.68,
         "CC0, 8.9M docs -- Magpie seed pool"),
    ],
    "model": [
        ("unsloth/Qwen3.8-27B", "model", None, 55.6, "Apache 2.0, base model (bf16)"),
    ],
    # Norwegian CPT corpora -- ~542 GB. Needs the external SSD: set NBQ_DATA to it first.
    "cpt": [
        ("danish-foundation-models/norwegian-dynaword", "dataset", ["data/*", "README.md"], 16.68, "CC0, curated -- best licence, best quality"),
        ("NbAiLab/NPSC",                          "dataset", None,  8.33, "CC0, speech transcripts -- spoken register"),
        ("NbAiLab/NCC",                           "dataset", None, 31.78, "National Library curated"),
        ("HPLT/HPLT2.0_cleaned",                  "dataset", ["nob_Latn/*", "nno_Latn/*"], 91.14, "CC0. Repo is 25.5 TB / 171 langs -- prefix is mandatory"),
        ("HuggingFaceFW/fineweb-2",               "dataset", ["data/nob_Latn/*", "data/nno_Latn/*"], 85.52, "ODC-BY. Multi-TB repo -- prefix is mandatory"),
        ("uonlp/CulturaX",                        "dataset", ["no/*"], 47.93, "NO licence tag; mC4/OSCAR terms. Norwegian only"),
        ("mimir-project/mimir-core",              "dataset", None, 260.48, "NO licence tag. Largest; fetch last"),
    ],
}

# Never fetch these, whatever the allow_patterns say. HF ClamAV flagged
# uonlp/CulturaX vi/vi_part_00035.parquet as containing an infection signature. It is Vietnamese
# and therefore already outside every prefix we use, so this is belt-and-braces. See
# docs/data_sources.md for why a ClamAV hit on a Common Crawl text shard is an expected
# false-positive pattern rather than an executable threat.
GLOBAL_IGNORE = ["vi/vi_part_00035.parquet", "*_removed/*"]


def run(names):
    todo = [(g, e) for g in names for e in GROUPS[g]]
    total = sum(e[3] for _, e in todo)
    print(f"Destination: {DEST}")
    print(f"{len(todo)} repos, ~{total:.1f} GB\n")
    done = 0.0
    for g, (repo, rtype, pats, gb, note) in todo:
        print(f"[{g}] {repo}  (~{gb:.3f} GB)  {note}")
        try:
            p = snapshot_download(
                repo_id=repo, repo_type=rtype, allow_patterns=pats,
                ignore_patterns=GLOBAL_IGNORE,
                local_dir=os.path.join(DEST, rtype + "s", repo.replace("/", "__")),
                max_workers=8,
            )
            done += gb
            print(f"    -> {p}   [{done:.1f}/{total:.1f} GB]\n")
        except Exception as e:
            print(f"    !! FAILED: {type(e).__name__}: {str(e)[:160]}\n")
    print(f"Done. ~{done:.1f} GB of ~{total:.1f} GB retrieved.")


if __name__ == "__main__":
    args = sys.argv[1:] or ["norwegian"]
    groups = list(GROUPS) if "all" in args else [a for a in args if a in GROUPS]
    if not groups:
        sys.exit(f"usage: {sys.argv[0]} [{'|'.join(GROUPS)}|all]")
    run(groups)
