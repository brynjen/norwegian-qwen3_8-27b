# R5 — Freeze an evaluation baseline

*Influences: the accept/reject decision on the finished model.*

## Why before training

There is exactly one shot at the SFT. Without a frozen baseline there is no way to prove the result
helped rather than harmed — only that it produces Norwegian, which a prompt can also do. The
baseline must be captured on the **untouched base model**, because after training it is gone.

The report has no eval harness; "NorEval-lignende stikkprøver" is not a plan.

## Capture

1. **Norwegian knowledge/reasoning anchor** — `NbAiLab/nb-global-mmlu` (14,327 rows, permissive).
   Scored, reproducible, and Norwegian-specific. Fix the prompt format and sampling parameters now
   and reuse them verbatim post-SFT.
2. **Held-out Norwegian chat prompts** — a fixed set covering Bokmål and Nynorsk, everyday and
   technical registers. Never trained on. Outputs archived for side-by-side comparison.
3. **Function calling** — the model must not lose tool use. Fixed prompt set, checked for parseable
   calls.
4. **Coding** — small smoke set; catches catastrophic forgetting of code ability.
5. **Vision smoke set — 5 to 10 images, captured now.** This is the one that cannot be
   reconstructed later. The report correctly flags that text-only SFT may degrade vision-grounded
   instruction following; detecting that requires knowing what the base model did on the *same
   images with the same prompts*. Capture both English and Norwegian prompts per image, so the
   Fase 3 strategy decision (Norwegian image answers vs. English fallback via system prompt) can be
   made on evidence.

## Contamination guard — new, and load-bearing

Most of our Norwegian training data is now repurposed **benchmark** data (NorQA collection, NorQuAD).
Training on a benchmark and then evaluating on it produces a meaningless number.

Before the baseline is captured, decide and record the split policy:

- Train only on the **train** splits of `ltg/norquad`, `ltg/nrk_quiz_qa`, `ltg/noropenbookqa`,
  `ltg/norcommonsenseqa`, `ltg/nortruthfulqa_*`; hold out their test splits entirely.
- Keep `NbAiLab/nb-global-mmlu` **completely out of training** — it is the primary scored anchor and
  must stay clean.
- Record exact split hashes with the baseline so contamination can be re-checked later.

If a source ends up needed in full for volume, drop it as an eval target rather than quietly
training on its test split.

## Determinism

Pin sampling parameters, seeds, and prompt templates, and store them with the outputs. A baseline
that cannot be reproduced exactly is not a baseline.

## Done when

All five artefact sets are archived with their configuration, and re-running the harness on the base
model reproduces them.
