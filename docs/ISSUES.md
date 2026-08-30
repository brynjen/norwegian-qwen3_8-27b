# Here you have issues that needs further clarifications or have limitations
Meaning if there are hardware or software issues outside of the repo (like a known limitation or hardware capability that prevents something). These are all things that needs to be discussed with user to figure out how we proceed. Keep the issues small in text here (max a paragraph) with each their own headline. If more details are needed, fill in that in a separate document per issue under docs/issues/. If an issue is fixed, remove it from the list and any corresponding document. If an issue is critical to progress then flag it by putting its discussion at the top of the roadmap.

## Norwegian SFT volume still requires Magpie generation
**Critical — flagged at the top of the roadmap.** After the research pass and the decision to relax
provenance rather than licence, the in-track Norwegian total is **43,226 rows** across 13 sources —
up 17,552 from the strict position, at no cost to the Apache 2.0 release. But `norwegian-alpaca`
(51,942) stays excluded on **licence**: it is a translation of Stanford Alpaca, whose upstream is
verified `cc-by-nc-4.0`, and a downstream re-tag cannot launder that. Much of what we hold is
repurposed benchmark data needing templating plus eval quarantine, and two gaps remain total that no
licence decision can fix: **no native Norwegian multi-turn data** and **no native Norwegian
chain-of-thought data** exist at any licence. Generation must cover both.
Details: [docs/issues/no-license-clean-norwegian-sft-corpus.md](issues/no-license-clean-norwegian-sft-corpus.md)

## Full-parameter CPT exceeds the hardware — LoRA-CPT is the path
Continued pretraining is wanted and the corpora are ready (541.87 GB, 6 of 7 verified fetchable), but
full-parameter CPT on 27.8B params needs 278 GB in the config we would actually want (166.8 GB in a
config we must not use, since Unsloth flags this architecture as NaN-prone without fp32 masters) —
against 96 GB VRAM, or 160 GB with 64 GB host RAM. NVMe offload lifts the capacity ceiling but not
the bandwidth one: ~18.5 s per optimizer step streaming from NVMe versus 0.12 s on-card turns a
multi-day run into a multi-month one. High-rank LoRA-CPT (r=128–256, embeddings included) fits
on-card, runs at full speed, consumes the whole corpus, and forgets far less — which matters given
the goal is Norwegian-first *while preserving* other capabilities.
Details: [docs/issues/full-cpt-exceeds-hardware.md](issues/full-cpt-exceeds-hardware.md)

## CulturaX: ClamAV-flagged file — investigated, no action needed
HuggingFace flags `vi/vi_part_00035.parquet` as unsafe on `uonlp/CulturaX`. It is Vietnamese, and
every fetch we make uses `allow_patterns=["no/*"]`, so it is out of scope by language. The finding is
ClamAV only — `pickleImportScan` found no imports, and pickle is the actual code-execution vector;
a signature hit on Common Crawl text is an expected false positive. A `GLOBAL_IGNORE` guard in the
download script excludes it regardless. Caveat: the Norwegian slice's 17 files are *unflagged* but
mostly unscanned (`queued`/`error`), so read them as text with pyarrow and never unpickle corpus files.
Details: [docs/issues/culturax-clamav-flagged-file.md](issues/culturax-clamav-flagged-file.md)

## "Attribution suffices" is an assumption, not a resolution
Data has been downloaded on the user's direction to assume model-card attribution discharges the
licence obligation and settle details later. That is strong for CC-BY/ODC-BY (attribution is the
whole obligation) and defensible for the unlicensed sets, but weak for NC and ShareAlike, which are
not attribution terms at all: NC restricts commercial use regardless of credit, and SA is
incompatible with an Apache 2.0 release by construction. The largest exposure is `norwegian-alpaca`
(51,942 rows, NC upstream) — which is also the weakest data we hold. Needed before publication, not
before training.
Details: [docs/issues/attribution-assumed-sufficient.md](issues/attribution-assumed-sufficient.md)

## aurora-sft-open is private/withdrawn, not gated
The report treats this as an unverified licence. In fact, authenticated requests with the gpu-box's
HF token return "Repository not found" for both `aurora-sft-open` and `aurora-sft` — private or
deleted, not a gated repo awaiting an access request. There is no HF button to press and existing
credentials do not help; it must be requested from Nasjonalbiblioteket directly. It did exist
(`borealis-27b` still tags `dataset:NbAiLab/aurora-sft`). A second, independent reason to stop
counting on it: the open Borealis models are Gemma-3-based and released under the Gemma licence, so
the SFT set very likely carries **Gemma flow-down**, which our track excludes. That is an inference
rather than a confirmed dataset licence, but combined with the repo being private it means this
should no longer be treated as a likely win. `mimir-instruction` (4,947 rows, reported human-authored)
is now the better target for the NB/Mimir enquiry.
Details: [docs/issues/aurora-sft-is-private-not-gated.md](issues/aurora-sft-is-private-not-gated.md)

## Norwegian datasets with no license tag
`mimir-project/mimir-core`, `mimir-project/mimir-instruction` and `NbAiLab/nb-smol-smoltalk2` are
all readable but carry no licence — and absence of a licence is not permission. `nb-smol-smoltalk2`
has a second problem: its `source` field shows `openhermes-50k`, so it carries GPT-4-derived content
that the chosen track excludes on provenance grounds regardless of licence. Two separate questions
must be put to NB/Mímir, and a permissive answer to the first does not settle the second. All three
are excluded until answered.
Details: [docs/issues/unlicensed-norwegian-datasets.md](issues/unlicensed-norwegian-datasets.md)

## Unsloth pins torch<2.12 while the gpu-box runs torch 2.13
A dedicated venv sidesteps the pin, and the driver is backward-compatible with torch 2.11 cu128
wheels that have sm_120 kernels. The real risk is downstream: Unsloth's vendored Gated DeltaNet
Triton kernels can be silently disabled on unsupported GPU/Triton combinations, dropping 48 of 64
layers to a pure-PyTorch path. That is a schedule risk, not a correctness one, but an unpredictable
one on a multi-day run. R1 treats a failed kernel check as a stop condition, not a warning.
Details: [docs/issues/unsloth-torch-pin-vs-box-torch.md](issues/unsloth-torch-pin-vs-box-torch.md)

## The GPU must be exclusively freed before R2
94 GB of the card's 96 GB is currently held by two vLLM engines, a diffusion worker and three python
processes. R2/R3 need the card; R0, R1 and all data/licensing work proceed in parallel without it.
The user has confirmed they will release the memory when we are ready to start, so this is tracked
on the R6 gate checklist rather than treated as a blocker.
Details: [docs/issues/gpu-must-be-exclusively-freed.md](issues/gpu-must-be-exclusively-freed.md)

---

## Resolved during assessment (kept briefly for context, delete once training starts)

**Host RAM (60 GB) vs the 56 GB merge — not a problem.** Unsloth's merge is shard-streaming and
GPU-accelerated: `_active_merge_device()` selects CUDA and `_merge_and_overwrite_lora` memory-maps
each of the 18 shards, merging per-tensor on the GPU. The full model is never resident in host RAM.
FP8_DYNAMIC additionally needs no calibration forward passes. R3 verifies rather than mitigates.

**xlam-function-calling-60k — decided against, no gate acceptance needed.** The report excluded it
as CC-BY-NC-4.0; it has since been relicensed cc-by-4.0, so it *could* have been used. It is not
needed: we already hold 133,617 in-track function-calling rows against its 59,962, and its
single-turn no-reasoning format works against the reasoning-weighted target. Reasoning recorded in
[docs/tasks/R4-data-readiness.md](tasks/R4-data-readiness.md).

**Disk — internal margin is shrinking.** Free space on the box went from 270 GB to 229 GB during
readiness work, consumed by other workloads rather than by us (our downloads total 625 MB). The SFT
path needs ~197 GB, leaving ~32 GB of margin. Re-check before pulling the base model and
OpenThoughts3; staging them on the external SSD may be safer. Original note follows.

**Disk — no second SSD needed for the SFT path alone.** With continued pretraining dropped, the budget is roughly base 56 +
merged 56 + FP8 28 + OpenThoughts3 28 + smoltalk2 subsets ~10 + Norwegian/small sets ~3 + adapters
~2 ≈ **185 GB against 270 GB free**. Optional headroom exists in the HF cache
(`krea--Krea-2-Turbo` 58 GB, `Huihui-Qwen3.8-27B-abliterated-NVFP4` 38 GB) but Krea-2 is in active
use by the running diffusion worker, so that is the user's call and is not required.
