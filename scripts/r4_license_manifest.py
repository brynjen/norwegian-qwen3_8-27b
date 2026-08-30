"""R4 -- generate the dataset licence manifest.

See docs/tasks/R4-data-readiness.md

Queries the HuggingFace API live for every dataset considered, records the licence tag and a
verbatim quote from the dataset card, and writes a CSV that backs the model-card NOTICE.

Track: permissive weights (Apache 2.0) + CC-BY/ODC-BY inputs with attribution.
Excluded on licence: NC, SA/copyleft, ND, Llama/Gemma flow-down, and anything unlicensed.
Provenance: model-distilled data IS permitted, and every dataset's generator is disclosed in the
`provenance` column. Provider ToS ("do not train a competing model") binds whoever accepted it --
the dataset creator -- not us as a downstream user, and permissive release on such data is standard
practice (Tulu, OLMo, OpenHermes, Molmo/PixMo). We disclose rather than relicense.

Rejected datasets are recorded too -- the manifest must show what was considered and why it was
dropped, not only what survived.

Usage: python r4_license_manifest.py [output.csv]
"""
import csv, json, re, sys, urllib.request, urllib.error
from datetime import date

API = "https://huggingface.co/api/datasets/"
RAW = "https://huggingface.co/datasets/{}/raw/main/README.md"

# (hf_id, role, status, provenance, note)
CANDIDATES = [
    # --- in track ---
    ("open-thoughts/OpenThoughts3-1.2M",            "reasoning",        "include",          "QwQ-32B (Apache 2.0)",                 "reasoning traces from a permissively licensed open model"),
    ("glaiveai/glaive-function-calling-v2",         "function-calling", "include",          "Glaive synthetic",                     ""),
    ("NousResearch/hermes-function-calling-v1",     "function-calling", "include",          "mixed synthetic",                      ""),
    ("ise-uiuc/Magicoder-Evol-Instruct-110K",       "coding",           "include",          "Evol-Instruct on open code",           "relicensed apache-2.0 after evol-codealpaca-v1 was relicensed"),
    ("ise-uiuc/Magicoder-OSS-Instruct-75K",         "coding",           "include",          "gpt-3.5-turbo",                        "MIT licence; readmitted under the relaxed provenance rule"),
    ("HuggingFaceTB/smoltalk2",                     "generalist",       "include-subsets",  "Qwen3-32B (Apache 2.0)",               "NO top-level licence; only the named new subsets are Apache 2.0"),
    ("nvidia/OpenCodeInstruct",                     "coding",           "include",          "NVIDIA synthetic",                     "CC-BY-4.0 -- requires NOTICE attribution"),
    # --- Norwegian ---
    ("ltg/norquad",                                 "norwegian-sft",    "include-template", "human-authored (native speakers)",     "CC0. 4,752 extractive QA, Bokmal. Template into instructions; quarantine test split from eval"),
    ("ltg/nrk_quiz_qa",                             "norwegian-sft",    "include-template", "human-authored (NRK quiz)",            "MIT. 4,930 native (nb 3,600 / nn 1,330) knowledge MC-QA"),
    ("ltg/noropenbookqa",                           "norwegian-sft",    "include-template", "human-authored (native speakers)",     "MIT. 3,515 native (nb 3,262 / nn 253). The `fact` field seeds a native rationale"),
    ("ltg/norcommonsenseqa",                        "norwegian-sft",    "include-template", "human-authored (native speakers)",     "MIT. 1,093 native (nb 998 / nn 95) commonsense reasoning"),
    ("ltg/nortruthfulqa_mc",                        "norwegian-sft",    "include-template", "human-authored (native speakers)",     "MIT. 545 native (nb 488 / nn 57)"),
    ("ltg/nortruthfulqa_gen",                       "norwegian-sft",    "include-template", "human-authored (native speakers)",     "MIT. 471 native (nb 346 / nn 125)"),
    ("ltg/norsummarize-instruct",                   "norwegian-sft",    "include",          "human-authored (native speakers)",     "MIT. 197 natively instruction-formatted summarization items"),
    ("ltg/norrewrite-instruct",                     "norwegian-sft",    "include",          "human-authored (native speakers)",     "MIT. 144 natively instruction-formatted rewriting items"),
    ("Sprakbanken/Norwegian_idioms",                "norwegian-sft",    "include-template", "human-authored + Apertium MT",         "CC0. 8,027 rows (3,259 native + 4,768 incl. translated). Nynorsk-bearing"),
    ("hhval/norwegian_qa",                          "norwegian-sft",    "include",          "human-authored (Sprakradet)",          "Apache 2.0. 1,095 native Q&A from Norway's official language council. High authenticity"),
    ("RuterNorway/OpenOrcaNo-15k",                  "norwegian-sft",    "include",          "gpt-3.5/gpt-4 via OpenOrca, MT to nb", "MIT licence; readmitted under the relaxed provenance rule. 15,000 rows, CoT-style system prompts"),
    ("RuterNorway/Fleurs-Alpaca-EN-NO",             "norwegian-sft",    "include",          "FLEURS + Alpaca-style templating",     "CC-BY-4.0. 1,457 EN->NO translation instruction pairs"),
    ("versae/magpie-qwen3-235B-A22B-bokmaal",       "norwegian-sft",    "include",          "Qwen3-235B-A22B (Apache 2.0)",         "2,000 rows -- template for our own Magpie generation"),
    ("danish-foundation-models/norwegian-dynaword", "magpie-seed",      "include",          "curated corpora (CC0 constituents)",   "CC0. Raw text: seed pool for Magpie, not SFT data"),
    # --- excluded ---
    ("CohereLabs/aya_dataset",                      "norwegian-sft",    "EXCLUDE", "human-annotated",            "contains ZERO Norwegian rows (full non-partial stats, 70 languages)"),
    ("CohereLabs/aya_collection",                   "norwegian-sft",    "EXCLUDE", "templated + NLLB MT",        "no Norwegian config among its 64"),
    ("OpenAssistant/oasst2",                        "norwegian-sft",    "EXCLUDE", "human volunteers",           "Apache 2.0 but NO Norwegian: 28 langs, da=40 sv=1, no nb-NO/nn-NO tag. oasst1 likewise"),
    ("NbAiLab/norwegian-alpaca",                    "norwegian-sft",    "EXCLUDE", "text-davinci-003, MT to nb", "LICENCE, not provenance: translation of Stanford Alpaca, whose upstream tatsu-lab/alpaca is verified cc-by-nc-4.0. A downstream cc-by-4.0 re-tag cannot remove an upstream NC restriction"),
    ("NorGLM/NO-Multi-QA-Sum",                      "norwegian-sft",    "EXCLUDE", "gpt-4, native-refined",      "LICENCE: cc-by-nc-sa-4.0 (NC and SA). Only 467 rows regardless"),
    ("NorGLM/NO-ConvAI2",                           "norwegian-sft",    "EXCLUDE", "MT from ConvAI2/PersonaChat","licence 'unknown'; upstream terms govern. 2018-era persona chitchat, low value"),
    ("NbAiLab/nb-smol-smoltalk2",                   "norwegian-sft",    "EXCLUDE", "openhermes-derived, MT",     "NO licence tag -- blocked on licence, not provenance. Pending NB's answer"),
    ("NbAiLab/aurora-sft-open",                     "norwegian-sft",    "EXCLUDE", "undocumented",               "private/withdrawn ('Repository not found' even authenticated); probable Gemma flow-down"),
    ("mimir-project/mimir-core",                    "norwegian-cpt",    "EXCLUDE", "curated corpora",            "no licence tag; absence of a licence is not permission"),
    ("mimir-project/mimir-instruction",             "norwegian-sft",    "EXCLUDE", "human-authored",             "no licence tag. 4,947 rows -- best outcome available from the Mimir enquiry"),
    ("teknium/OpenHermes-2.5",                      "generalist",       "EXCLUDE", "primarily gpt-4",            "no determinable licence ('the FAFO license') -- blocked on licence, not provenance"),
    ("allenai/tulu-3-sft-mixture",                  "generalist",       "EXCLUDE", "mixed",                      "ODC-BY overall but contains NC subsets; usable only with per-subset filtering"),
    ("Salesforce/xlam-function-calling-60k",        "function-calling", "EXCLUDE", "DeepSeek-V2 + Mixtral-8x22B","relicensed cc-by-4.0 so usable, but declined: 133,617 in-track FC rows already held and its single-turn no-reasoning format dilutes the reasoning-weighted target"),
    ("HPLT/HPLT2.0_cleaned",                        "norwegian-cpt",    "EXCLUDE", "web crawl",                  "CC0 and usable, but continued pretraining was dropped (SFT-only)"),
    ("utter-project/EuroBlocks-SFT-Synthetic",      "generalist",       "EXCLUDE", "Llama-3.1-405B",             "LICENCE: contains Llama 3.1 flow-down components"),
]

SMOLTALK2_APACHE = [
    "aya_dataset_Qwen3_32B_think", "multi_turn_reasoning_if_think",
    "smolagents_toolcalling_traces_think", "smoltalk_everyday_convs_reasoning_Qwen3_32B_think",
    "smoltalk_multilingual8_Qwen3_32B_think", "smoltalk_systemchats_Qwen3_32B_think",
    "table_gpt_Qwen3_32B_think",
]

SMOLTALK2_QUOTE = (
    "All the new datasets (aya_dataset-Qwen3-32B, multi-turn-reasoning-if, "
    "smolagents-toolcalling-traces, smoltalk-everyday-convs-reasoning-Qwen3-32B, "
    "smoltalk-multilingual8-Qwen3-32B, smoltalk-systemchats-Qwen3-32B, table-gpt-Qwen3-32B, "
    "tulu_3_8b_pref_mix_qwen3_32b_qwen3_06b_think) are licensed under Apache 2.0."
)

# Match whole lines rather than sentences: licence statements routinely contain markdown
# links whose URLs have dots in them, and a sentence-based regex truncates mid-quote.
LICENCE_RE = re.compile(
    r"\b(licen[cs]ed?\s+under|is\s+licen[cs]ed|we\s+licen[cs]e|CC0|Apache License|"
    r"ODC-BY|Open Data Commons|Creative Commons Attribution|public domain)\b", re.I)


def get(url, timeout=30):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return f"__HTTP_{e.code}__"
    except Exception as e:
        return f"__ERR_{type(e).__name__}__"


def licence_quote(hf_id):
    """Verbatim licence evidence from the dataset card.

    Prefer a prose licence statement. Many cards declare the licence only in the YAML
    frontmatter -- that declaration IS the licence grant, so quote it rather than
    reporting the card as unlicensed.
    """
    txt = get(RAW.format(hf_id))
    if txt.startswith("__"):
        return "", txt
    front, body = "", txt
    if txt.startswith("---"):
        parts = txt.split("---", 2)
        if len(parts) >= 3:
            front, body = parts[1], parts[2]
    for line in body.splitlines():
        if LICENCE_RE.search(line):
            q = " ".join(line.strip().lstrip("#*->| ").split())
            if 25 < len(q) < 400:
                return q, ""
    for line in front.splitlines():
        if re.match(r"\s*license\s*:", line, re.I):
            return f"(dataset card frontmatter) {line.strip()}", ""
    return "", "no licence statement in card or frontmatter"


rows = []
print(f"{'dataset':50s} {'status':20s} {'licence tag'}")
print("-" * 100)
for hf_id, role, status, prov, note in CANDIDATES:
    meta = get(API + hf_id)
    if meta.startswith("__"):
        tag, quote, err = "", "", meta
    else:
        d = json.loads(meta)
        tags = [t.split(":", 1)[1] for t in d.get("tags", []) if t.startswith("license:")]
        tag = "|".join(tags)
        quote, err = licence_quote(hf_id)
    rows.append({
        "hf_id": hf_id, "role": role, "status": status,
        "license_tag": tag or "(none)", "license_quote": quote, "provenance": prov,
        "url": f"https://huggingface.co/datasets/{hf_id}",
        "retrieved": date.today().isoformat(), "note": note, "fetch_error": err,
    })
    print(f"{hf_id:50s} {status:20s} {tag or '(none)':20s}{('  !' + err) if err else ''}")

for sub in SMOLTALK2_APACHE:
    rows.append({
        "hf_id": f"HuggingFaceTB/smoltalk2:{sub}", "role": "generalist", "status": "include",
        "license_tag": "apache-2.0", "license_quote": SMOLTALK2_QUOTE,
        "provenance": "Qwen3-32B (Apache 2.0)",
        "url": "https://huggingface.co/datasets/HuggingFaceTB/smoltalk2",
        "retrieved": date.today().isoformat(),
        "note": "named Apache subset -- pull individually, never the 87.7 GB whole repo",
        "fetch_error": "",
    })

out = sys.argv[1] if len(sys.argv) > 1 else "license_manifest.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

inc = sum(r["status"].startswith("include") for r in rows)
exc = sum(r["status"] == "EXCLUDE" for r in rows)
missing = [r["hf_id"] for r in rows if r["status"].startswith("include") and not r["license_quote"]]
print("-" * 100)
print(f"{len(rows)} rows -> {out}   ({inc} included, {exc} excluded)")
if missing:
    print(f"WARNING: {len(missing)} included dataset(s) have no verbatim licence quote:")
    for m in missing:
        print(f"  - {m}")
