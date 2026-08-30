# This is the roadmap, here you put what we should be working on
Fill in steps with a short paragraph to describe it as well as sorting them in order. We should also have a word or two to describe what it influences. More details for the step can be put in docs/tasks as a document per step in the roadmap. When a step is complete remove it from the roadmap and delete any corresponding documents.

# INTENTION
This repo is meant to be a path for us to fine tune qwen3.8:27b to norwegian. This is done by others on smaller models (nasjonalbiblioteket https://ai.nb.no/models/) - we are making one with a bigger model namely qwen3.8:27b. Goal of the repository is to facilitate the fine tuning on the "gpu-box" which can be accessed locally. When done it will be uploaded to huggingface (handled by user).

# CRITICAL — needs discussion before the mixture is fixed

**Norwegian volume still requires Magpie generation, whatever the licence.** The track is now
*permissive weights (Apache 2.0) with provenance disclosed rather than excluded* — model-distilled
data is allowed and every generator is recorded in `docs/license_manifest.csv` for the model-card
NOTICE. That relaxation recovered **17,552 rows** at no cost to the release, bringing the in-track
Norwegian total to **43,226** across 13 sources, including 1,860 native Nynorsk.

`NbAiLab/norwegian-alpaca` (51,942) remains excluded on **licence**, not provenance: it translates
Stanford Alpaca, whose upstream is verified `cc-by-nc-4.0`, and a downstream `cc-by-4.0` re-tag
cannot launder an upstream NC restriction.

Two gaps remain total and no licence decision can fix either: **no native Norwegian multi-turn data**
and **no native Norwegian chain-of-thought data** exist anywhere. Much of what we do hold is
repurposed benchmark data that needs templating and whose test splits must be quarantined from our
own eval. The open question is how much of the model's Norwegian behaviour may be self-generated.
**Continued pretraining is back in scope, as LoRA-CPT.** 541.87 GB of Norwegian corpora are
identified and 6 of 7 verified byte-fetchable; an external SSD is being procured (2 TB recommended —
542 GB raw plus a similar amount for tokenised copies). Full-parameter CPT is hardware-blocked and
that is settled: it needs 278 GB in the config we would actually want, against 96 GB VRAM or 160 GB
with host RAM, and NVMe offload lifts the capacity ceiling but not the bandwidth one. High-rank
LoRA-CPT (r=128–256, embeddings included) fits on-card, runs at full speed, consumes the whole
corpus, and forgets far less — which matters given the goal is preservation plus Norwegian.

Download links: [docs/data_sources.md](data_sources.md). Full inventory of Norwegian data after a
884-dataset sweep, including the 2.3M-row NorMistral prompt set and 1.1M Nynorsk rows:
[docs/norwegian_data_inventory.md](norwegian_data_inventory.md).
See [ISSUES.md](ISSUES.md) and [docs/issues/no-license-clean-norwegian-sft-corpus.md](issues/no-license-clean-norwegian-sft-corpus.md).

# THE FULL PLAN

A single step-by-step reference covering the whole project — verified hardware and versions, the base
model's architecture, every dataset with links, row counts and on-disk paths, the seven-step pipeline,
what is still missing, and what the result can realistically be expected to be:

**[docs/PLAN.html](PLAN.html)** — open in a browser.

Datasets already fetched are listed with their path under `/home/brynje/nbqwen-data/datasets/` on the
gpu-box. The detail behind each section lives in the documents linked below.

# STEPS

We are on **Step 1 of 3**: get everything in order. Step 2 is the single SFT run (no do-over);
Step 3 is the full run through to the HuggingFace release. The research report
([docs/resarch_fine_tune_norwegian_qwen3_8_27b.md](resarch_fine_tune_norwegian_qwen3_8_27b.md)) has
been audited — it is substantially correct on architecture and licensing, but the defects it
contains are recorded in [BUGS.md](BUGS.md) and must be corrected before anything is copied out of
it. Confirmed during the audit: Qwen3.8-27B is a new weight release on the **Qwen3.5 architecture**
(`Qwen3_5ForConditionalGeneration`, identical configs), so all qwen3_5 tooling support transfers to
us by construction.

## R1 — Build and prove the training environment
Dedicated venv at `~/.venvs/nbqwen`, isolated from the vLLM venvs that serve the user's other
workloads. Unsloth pins torch<2.12 while the box runs 2.13, so the venv brings its own torch. The
substantive check is not the pin but the Gated DeltaNet Triton kernels: if they are silently
disabled, 48 of 64 layers drop to a pure-PyTorch path and a multi-day run becomes unpredictable.
A failed kernel check is a stop condition, not a warning.
*Influences: everything downstream.* → [docs/tasks/R1-training-environment.md](tasks/R1-training-environment.md)

## R2 — Model load and LoRA attachment assertion
Load in bf16 via `FastVisionModel` and assert on the adapted-module list before any training. This
is the highest-value check in readiness, because the two worst defects in the report are invisible
at train time: the loss falls and the throughput looks right while three-quarters of the token-mixing
layers go untouched and the MTP head quietly gets trained. Asserts 16/48/64 adapted layers and zero
`visual.*` / `mtp.*` trainable modules. Needs the GPU freed.
*Influences: correctness of the entire SFT.* → [docs/tasks/R2-model-load-and-lora-assertion.md](tasks/R2-model-load-and-lora-assertion.md)

## R3 — Capacity budget
Measure peak VRAM at the intended sequence length and batch size — the only real constraint, and the
one where an OOM 30 hours into a no-do-over run is the worst available outcome. Host RAM and disk
were both investigated and cleared during the audit, so merge and FP8 are verification steps rather
than risks.
*Influences: whether the run completes, and whether merge/quantisation are reachable.* → [docs/tasks/R3-capacity-budget.md](tasks/R3-capacity-budget.md)

## R4 — Data readiness
Chase the Norwegian corpora (NB and Mímir enquiries, `norwegian-alpaca` quality sampling), stand up
Magpie generation as the volume source, build the license manifest that backs the model-card NOTICE,
and re-derive the mixture against measured row counts with a stated token budget. Downloads are by
named subset only — smoltalk2 is 87.7 GB whole-repo with no top-level license.
*Influences: what the model learns, and the defensibility of the Apache-2.0 release.* → [docs/tasks/R4-data-readiness.md](tasks/R4-data-readiness.md)

## R4b — Acquire and prepare the CPT corpora
541.87 GB of Norwegian pretraining text across seven corpora, six verified byte-fetchable today
(CulturaX needs a one-click gate acceptance). Blocked on the external SSD arriving. Work: mount and
point `NBQ_DATA` at it, fetch with the language prefixes (HPLT and fineweb-2 are 25.5 TB and
multi-TB repos respectively and must never be fetched bare), then dedupe, quality-filter and
tokenise. Quality order: dynaword > NCC > HPLT > fineweb-2 > CulturaX > mimir-core.
*Influences: the depth of the model's Norwegian, as opposed to its willingness to speak it.* → [docs/data_sources.md](data_sources.md)

## R5 — Freeze an evaluation baseline
Capture and archive a reproducible eval of the **untouched base model** before any weights move,
including a vision smoke set. Without it there is no way to show the SFT helped rather than harmed,
and the vision baseline in particular cannot be reconstructed after training.
*Influences: the accept/reject decision on the finished model.* → [docs/tasks/R5-eval-baseline.md](tasks/R5-eval-baseline.md)

## R6 — Go/no-go gate
The explicit checklist that unlocks Step 2. Every line green, checked by execution rather than
assertion. No training happens in Step 1.
*Influences: whether we start the run at all.* → [docs/tasks/R6-readiness-gate.md](tasks/R6-readiness-gate.md)
