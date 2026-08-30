# Data sources — download links and commands

Companion to [`license_manifest.csv`](license_manifest.csv), which carries the licence and
provenance evidence. This file is about *getting the bytes*.

Everything downloads to the gpu-box. Script: [`scripts/r4_download.py`](../scripts/r4_download.py)

```bash
ssh brynje@192.168.0.74
~/.venvs/nbqwen/bin/python ~/r4_download.py norwegian    # ~0.7 GB  -- DONE
~/.venvs/nbqwen/bin/python ~/r4_download.py english      # ~37 GB
~/.venvs/nbqwen/bin/python ~/r4_download.py seed         # ~16.7 GB
~/.venvs/nbqwen/bin/python ~/r4_download.py model        # ~56 GB
```

Destination defaults to `/home/brynje/nbqwen-data`; override with `NBQ_DATA`. **Point this at the
1 TB drive** once it is mounted.

---

## Downloaded — Norwegian SFT (625 MB, complete)

| Rows | Dataset | Licence | Link |
|---:|---|---|---|
| 15,000 | `RuterNorway/OpenOrcaNo-15k` | MIT | https://huggingface.co/datasets/RuterNorway/OpenOrcaNo-15k |
| 8,027 | `Sprakbanken/Norwegian_idioms` | CC0 | https://huggingface.co/datasets/Sprakbanken/Norwegian_idioms |
| 4,930 | `ltg/nrk_quiz_qa` | MIT | https://huggingface.co/datasets/ltg/nrk_quiz_qa |
| 4,752 | `ltg/norquad` | CC0 | https://huggingface.co/datasets/ltg/norquad |
| 3,515 | `ltg/noropenbookqa` | MIT | https://huggingface.co/datasets/ltg/noropenbookqa |
| 2,000 | `versae/magpie-qwen3-235B-A22B-bokmaal` | Apache 2.0 | https://huggingface.co/datasets/versae/magpie-qwen3-235B-A22B-bokmaal |
| 1,457 | `RuterNorway/Fleurs-Alpaca-EN-NO` | CC-BY-4.0 | https://huggingface.co/datasets/RuterNorway/Fleurs-Alpaca-EN-NO |
| 1,095 | `hhval/norwegian_qa` | Apache 2.0 | https://huggingface.co/datasets/hhval/norwegian_qa |
| 1,093 | `ltg/norcommonsenseqa` | MIT | https://huggingface.co/datasets/ltg/norcommonsenseqa |
| 545 | `ltg/nortruthfulqa_mc` | MIT | https://huggingface.co/datasets/ltg/nortruthfulqa_mc |
| 471 | `ltg/nortruthfulqa_gen` | MIT | https://huggingface.co/datasets/ltg/nortruthfulqa_gen |
| 197 | `ltg/norsummarize-instruct` | MIT | https://huggingface.co/datasets/ltg/norsummarize-instruct |
| 144 | `ltg/norrewrite-instruct` | MIT | https://huggingface.co/datasets/ltg/norrewrite-instruct |

### Downloaded on the "attribution suffices" assumption

Licence not actually resolved. Kept separate so the assumption stays visible and the decision can be
revisited before release — see [ISSUES.md](ISSUES.md).

| Rows | Dataset | Status | Link |
|---:|---|---|---|
| 282,596 | `NorGLM/NO-ConvAI2` | licence "unknown"; MT PersonaChat, low value | https://huggingface.co/datasets/NorGLM/NO-ConvAI2 |
| 51,942 | `NbAiLab/norwegian-alpaca` | **NC upstream** (Stanford Alpaca cc-by-nc-4.0) | https://huggingface.co/datasets/NbAiLab/norwegian-alpaca |
| ~460 MB | `NbAiLab/nb-smol-smoltalk2` | **no licence tag** | https://huggingface.co/datasets/NbAiLab/nb-smol-smoltalk2 |
| 4,947 | `mimir-project/mimir-instruction` | **no licence tag**; human-authored | https://huggingface.co/datasets/mimir-project/mimir-instruction |
| 467 | `NorGLM/NO-Multi-QA-Sum` | cc-by-nc-**sa**-4.0; multi-turn + CoT | https://huggingface.co/datasets/NorGLM/NO-Multi-QA-Sum |
| small | `NorGLM/NO-Alpaca-Plus` | cc-by-nc-sa-4.0 | https://huggingface.co/datasets/NorGLM/NO-Alpaca-Plus |

**Unavailable at any licence:** `NbAiLab/aurora-sft-open` — private/withdrawn, returns
"Repository not found" even authenticated.

---

## Not yet downloaded — English replay (~37 GB)

| Dataset | Licence | GB | Link |
|---|---|---:|---|
| `open-thoughts/OpenThoughts3-1.2M` | Apache 2.0 | 28.19 | https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M |
| `nvidia/OpenCodeInstruct` | CC-BY-4.0 | 6.86 | https://huggingface.co/datasets/nvidia/OpenCodeInstruct |
| `HuggingFaceTB/smoltalk2` *(7 Apache subsets only)* | Apache 2.0 | 1.46 | https://huggingface.co/datasets/HuggingFaceTB/smoltalk2 |
| `glaiveai/glaive-function-calling-v2` | Apache 2.0 | 0.27 | https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2 |
| `ise-uiuc/Magicoder-Evol-Instruct-110K` | Apache 2.0 | 0.26 | https://huggingface.co/datasets/ise-uiuc/Magicoder-Evol-Instruct-110K |
| `ise-uiuc/Magicoder-OSS-Instruct-75K` | MIT | 0.20 | https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K |
| `NousResearch/hermes-function-calling-v1` | Apache 2.0 | 0.07 | https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1 |

> **smoltalk2 trap:** the repo is 87.7 GB with **no top-level licence**. Only the 7 named subsets are
> Apache 2.0. `r4_download.py` uses `allow_patterns` to fetch 1.46 GB instead of 87.7 GB. Never
> `snapshot_download` this repo bare. Explicitly excluded: `OpenHermes_2.5_no_think`,
> `xlam_traces_no_think` — the README's "existing public datasets", not covered by its Apache grant.

## Base model (~56 GB)

| Repo | Licence | Link |
|---|---|---|
| `unsloth/Qwen3.8-27B` | Apache 2.0 | https://huggingface.co/unsloth/Qwen3.8-27B |
| `Qwen/Qwen3.8-27B` *(upstream)* | Apache 2.0 | https://huggingface.co/Qwen/Qwen3.8-27B |

---

## Norwegian pretraining corpora — for the CPT stage

Verified download-ready by `scripts/r4_corpus_readiness.py`, which resolves each repo, sizes the
Norwegian slice with the correct path prefix, and byte-range-fetches a real file to prove the bytes
are reachable with the current token.

| Corpus | Licence | GB | Ready | Notes |
|---|---|---:|---|---|
| `mimir-project/mimir-core` | **none** | 260.48 | OK | Largest by far. No licence tag |
| `HPLT/HPLT2.0_cleaned` `nob_Latn`+`nno_Latn` | CC0 | 91.14 | OK | Repo is 25.5 TB / 171 langs — **never fetch bare** |
| `HuggingFaceFW/fineweb-2` `nob_Latn`+`nno_Latn` | ODC-BY | 85.52 | OK | Skip the `*_removed` dirs (filtered-out docs) |
| `uonlp/CulturaX` `no` | **none** | 47.93 | OK | Access granted. See the ClamAV note below |
| `NbAiLab/NCC` | cc | 31.78 | OK | National Library curated |
| `danish-foundation-models/norwegian-dynaword` | **CC0** | 16.68 | OK | Curated, actively maintained, cleanest licence |
| `NbAiLab/NPSC` | CC0 | 8.33 | OK | Speech transcripts — spoken register |
| **Total** | | **541.87** | **7/7** | |

**SSD sizing:** ~542 GB raw. Tokenised and packed copies typically need a similar amount again, so
size for **~1.1 TB minimum; 2 TB to work comfortably** with room for checkpoints and intermediate
shards.

**All seven verified byte-fetchable.** No blockers remain on the data side.

**CulturaX ClamAV flag:** HuggingFace marks `vi/vi_part_00035.parquet` unsafe. It is Vietnamese and
outside our `no/*` prefix, the finding is ClamAV-only (no pickle imports), and a signature hit on
Common Crawl text is an expected false positive. `r4_download.py` excludes it via `GLOBAL_IGNORE`
regardless. Full analysis: [`issues/culturax-clamav-flagged-file.md`](issues/culturax-clamav-flagged-file.md).
CulturaX is still the lowest-priority corpus: no licence tag, mC4/OSCAR terms, and crawl-derived like
HPLT and fineweb-2 so likely redundant after dedup.

Quality ordering, best first: **norwegian-dynaword** (CC0, curated) > **NCC** (National Library) >
**HPLT** (cleaned crawl) > **fineweb-2** (cleaned crawl) > **CulturaX** > **mimir-core** (largest,
unlicensed).

### Fetching the language-partitioned repos

Both HPLT and fineweb-2 are enormous multilingual repos. Always use a prefix:

```python
from huggingface_hub import snapshot_download

snapshot_download("HPLT/HPLT2.0_cleaned", repo_type="dataset",
                  allow_patterns=["nob_Latn/*", "nno_Latn/*"],
                  local_dir="/mnt/ssd/hplt-no")

snapshot_download("HuggingFaceFW/fineweb-2", repo_type="dataset",
                  allow_patterns=["data/nob_Latn/*", "data/nno_Latn/*"],
                  ignore_patterns=["*_removed/*"],
                  local_dir="/mnt/ssd/fineweb2-no")
```

## Disk budget

| Item | GB |
|---|---:|
| Base model | 56 |
| Merged model | 56 |
| FP8 export | 28 |
| English replay | 37 |
| Norwegian SFT | 0.7 |
| Magpie seed (dynaword) | 17 |
| Adapters / checkpoints | 2 |
| **Core SFT path (internal disk)** | **~197** |
| Norwegian CPT corpora (external SSD) | 542 |
| Tokenised / packed copies | ~542 |
| **CPT total (external SSD)** | **~1,084** |

**Watch the internal disk.** It was 270 GB free at the start of this work and is **229 GB** now —
41 GB consumed by other workloads on the box, not by us (our downloads total 625 MB). The SFT path
needs ~197 GB, so the margin is down to ~32 GB and shrinking. Re-check `df -h /` before pulling the
base model (56 GB) and OpenThoughts3 (28 GB), and consider staging those on the external SSD too
rather than assuming the internal disk will hold.

The CPT corpora and their tokenised forms are what the external drive is primarily for:
**2 TB recommended.**
