# Norwegian data inventory

Result of a systematic sweep: 884 datasets scanned across language-tag filters, 20 organisation
catalogues and 8 keyword searches. Every figure below was verified against the live API or by
downloading and counting.

**This supersedes the earlier claim that "only 43k Norwegian rows exist in the world."** That number
was Norwegian data *already in instruction format*, and it was far too pessimistic even for that.

---

## The headline find

**`norallm/normistral-11b-thinking-training` — Apache 2.0, 3.1 GB, downloaded.**

The training data behind NorMistral-11B-thinking, released as a dataset.

| | Rows |
|---|---:|
| Total | 2,316,940 |
| Bokmål prompts | 1,157,495 |
| **Nynorsk prompts** | **1,112,060** |
| With a reference `target` | 1,633,201 |
| Math with **verifiable** answers | 449,294 |
| Code with solutions | 414,489 |

**What it is:** an RL prompt set, schema `{prompt, target, language, original_prompt}`. The prompts
are genuine Norwegian, translated by NorMistral — a Norwegian-specialised model, not a general one.

**What it is not:** ready-made instruction→response pairs. `target` is often the *English* original
response, or a verifiable answer value. Do not mistake 2.3M rows for 2.3M SFT pairs.

**Why it matters most:** it removes Qwen from the instruction side entirely. Magpie would have had
Qwen invent both question and answer, so drift enters twice. Now the questions are authentic
Norwegian and only the responses are generated — and for the 864k math/code rows we can verify
correctness and reject failures.

---

## Other genuinely useful finds

| Source | Licence | Size | What it is |
|---|---|---:|---|
| `clips/mqa` (`no-*`) | **CC0** | ~1.75M Q | **Real Norwegian FAQ/CQA scraped from Norwegian sites** (finn.no etc.) with accepted answers. Authentic register, natural phrasing. Lowercased; customer-service domain |
| `clips/mfaq` (`no_flat`) | **CC0** | 37,711 | Flat FAQ pairs, same source family |
| `NbAiLab/ndla_parallel_paragraphs` | per-row | 191,695 | **Bokmål↔Nynorsk parallel educational paragraphs**, professionally edited. Per-row `nb_license`/`nn_license` and creator fields |
| `NbAiLab/maalfrid_parallel` | (none) | 274,267 | Government web text; `nob_nno` 39,291, `nob_eng` 196,484, `nno_eng` 38,492 |
| `KBLab/overlim` (`*_nb`) | CC-BY-4.0 | ~1M | NLU tasks translated to Bokmål — mnli 402,517, qqp 404,276, qnli 110,206, sst 68,221, boolq 12,697. Templatable into instructions |
| `ltg/nb-samtale-conversations` | **CC0** | 35 convs | Real transcribed Norwegian conversation with speaker metadata incl. orthography (bm/nn) and dialect. Tiny but genuinely native multi-turn |
| `Sprakbanken/nb_samtale` | **CC0** | — | Conversational speech corpus, same source |

## Found, but narrower than it looks

**`CohereLabs/xP3x` (`nob_Latn` 1,300,607 + `nno_Latn` 1,229,699 + `nor_Latn` 93,116) — Apache 2.0.**

2.6M rows sounds transformative. It is not: the Norwegian portion is **100% machine-translation
tasks** — 1,223,481 rows from `facebook/flores` and 77,126 from `Helsinki-NLP/tatoeba_mt`, across
three translation templates (`command-x-x`, `continuation-x-x`, `question-x-x`). Prompts look like
*"A text in Igbo: … What's the text in Norwegian Bokmål?"*

The Norwegian **targets** are human-quality (FLORES is professionally translated), so it is good
Norwegian text. But as SFT it teaches translation and nothing else. Useful in small quantity for
translation capability; actively harmful at scale in a general instruction mix.

---

## Large machine-translated corpora (CPT supplements only)

| Corpus | Licence | Norwegian GB | Rows (nob/nno) |
|---|---|---:|---|
| `Helsinki-NLP/nemotron-cc-translated` | **CC0** | 333.59 | 156.4M each |
| `HuggingFaceFW/finetranslations` | ODC-BY | 286.24 | 32.1M / 1.2M |
| `Helsinki-NLP/fineweb-edu-translated` | ODC-BY | 192.52 | 36.7M each |
| **Total** | | **812.35** | |

**Treat these as supplements, not the core.** They are machine-translated, and translationese is the
same *class* of problem as the Danish drift we are trying to fix — adding 812 GB of MT Norwegian to
CPT risks reinforcing unnatural Norwegian rather than correcting it. Native text is what fixes
naturalness.

If any are used, `fineweb-edu-translated` is the best of the three (educational source material,
high-quality inputs) and `nemotron-cc-translated` has the cleanest licence (CC0).

---

## Consolidated position

| Category | Volume |
|---|---:|
| Native Norwegian CPT corpora | 541.87 GB |
| MT Norwegian CPT corpora (supplementary) | 812.35 GB |
| Norwegian prompts (NorMistral, Apache 2.0) | 2,316,940 |
| — of which Nynorsk | 1,112,060 |
| — of which verifiable math/code | 863,783 |
| Real Norwegian Q&A (CC0, clips) | ~1.79M |
| Norwegian instruction-format rows (earlier inventory) | 43,226 |
| nb↔nn parallel human text | 230,986 |

**Nynorsk went from 1,860 rows to over 1.1 million.** That was the single worst estimate in the
earlier analysis.

## What this changes about the plan

1. **Magpie is demoted** from volume source to one component. We no longer need a model to invent
   Norwegian questions — there are 2.3M real ones.
2. **Rejection sampling replaces blind generation** for the 863,783 math/code rows with verifiable
   targets: generate a Norwegian response, check the answer, discard failures.
3. **Instruction backtranslation** over NDLA and Målfrid gives genuine *human-written* Norwegian as
   response content — no generation on the response side at all.
4. **CPT stays the priority** and stays native-first. It raises the ceiling that everything else
   depends on, and MT corpora do not substitute for it.
5. **Drift filtering** is now concrete: `NbAiLab/nbnn_language_detection` (Apache 2.0) classifies
   Bokmål vs Nynorsk and can gate generated output.

## Still open

- `mimir-project/mimir-instruction` (4,947 human-authored) — licence unstated
- `NbAiLab/aurora-sft-open` — private/withdrawn, probable Gemma flow-down
- `NbAiLab/ndla_parallel_paragraphs` and `maalfrid_parallel` — per-row / unstated licences to confirm
