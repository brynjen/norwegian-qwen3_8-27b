# Norwegian SFT data: what actually exists

Updated after an external research pass (every claim re-verified here) and after the licence-track
decision to **relax provenance rather than licence**.

## The track

**Weights release Apache 2.0.** Inputs may be CC0 / Apache / MIT / CC-BY / ODC-BY, with attribution.

**Excluded on licence:** NC, ShareAlike/copyleft, ND, Llama/Gemma flow-down, and anything with no
licence at all.

**Provenance is disclosed, not excluded.** Model-distilled data is permitted. A provider ToS
("do not train a competing model") is a contract binding whoever accepted it -- the dataset creator
-- not a copyright restriction flowing to a downstream user, and permissive release on such data is
standard practice (Tulu, OLMo, OpenHermes, Molmo/PixMo). Every dataset's generator is recorded in the
`provenance` column of `docs/license_manifest.csv` and goes into the model-card NOTICE.

## In track: 43,226 Norwegian rows

| Rows | Source | Licence | Provenance |
|---:|---|---|---|
| 15,000 | `RuterNorway/OpenOrcaNo-15k` | MIT | gpt-3.5/4 via OpenOrca, MT to nb |
| 8,027 | `Sprakbanken/Norwegian_idioms` | CC0 | human + Apertium MT |
| 4,930 | `ltg/nrk_quiz_qa` | MIT | human (NRK quiz) |
| 4,752 | `ltg/norquad` | CC0 | human, native speakers |
| 3,515 | `ltg/noropenbookqa` | MIT | human, native speakers |
| 2,000 | `versae/magpie-qwen3-235B-A22B-bokmaal` | Apache 2.0 | Qwen3-235B-A22B |
| 1,457 | `RuterNorway/Fleurs-Alpaca-EN-NO` | CC-BY-4.0 | FLEURS + Alpaca templating |
| 1,095 | `hhval/norwegian_qa` | Apache 2.0 | human -- **Sprakradet**, Norway's official language council |
| 1,093 | `ltg/norcommonsenseqa` | MIT | human, native speakers |
| 545 | `ltg/nortruthfulqa_mc` | MIT | human, native speakers |
| 471 | `ltg/nortruthfulqa_gen` | MIT | human, native speakers |
| 197 | `ltg/norsummarize-instruct` | MIT | human, native speakers |
| 144 | `ltg/norrewrite-instruct` | MIT | human, native speakers |
| **43,226** | | | |

**Native Nynorsk: 1,860 rows** (nrk_quiz_qa 1,330 + noropenbookqa 253 + nortruthfulqa 182 +
norcommonsenseqa 95). This is the entire clean supply and will not grow from Bokmal-seeded generation.

Two caveats that still bind:

- **Much of this is repurposed benchmark data.** NorQA and NorQuAD ship as multiple-choice or
  extractive evaluation sets. Training on them requires templating into instruction form **and**
  quarantining their test splits from our own eval, or R5's baseline is contaminated. See
  [[../tasks/R5-eval-baseline]]. `noropenbookqa`'s `fact` field is the closest thing to native
  Norwegian chain-of-thought in existence.
- Only `norsummarize-instruct` (197) and `norrewrite-instruct` (144) are natively instruction-shaped.

## Excluded, and why

**On licence:**

| Source | Rows | Reason |
|---|---:|---|
| `NbAiLab/norwegian-alpaca` | 51,942 | Its card says it is a translation of Stanford Alpaca; upstream `tatsu-lab/alpaca` is verified **cc-by-nc-4.0**. A downstream `cc-by-4.0` re-tag cannot remove an upstream NC restriction |
| `NorGLM/NO-Multi-QA-Sum` | 467 | cc-by-nc-**sa**-4.0 (NC *and* SA). Tiny regardless |
| `NorGLM/NO-ConvAI2` | 282,596 | licence "unknown"; upstream ConvAI2/PersonaChat terms govern. 2018-era persona chitchat, low value even if cleared |
| `NbAiLab/nb-smol-smoltalk2` | ~460 MB | **no licence tag.** Blocked on licence, not provenance -- pending NB |
| `mimir-project/mimir-instruction` | 4,947 | no licence tag. Reported human-authored; best available outcome from the Mimir enquiry |
| `NbAiLab/aurora-sft-open` | ? | private/withdrawn; probable Gemma flow-down |

**On absence of Norwegian** -- all three were load-bearing in the research report's "do immediately"
list and none survived verification:

| Claim | Reality |
|---|---|
| `aya_dataset` has a Norwegian slice | **Zero.** 70 languages, no nor/nob/nno |
| `aya_collection` has Norwegian | **No Norwegian config** among 64 |
| `oasst2` has 196 `nb-NO` messages -- "best native multi-turn source" | **Zero.** 28 langs, da=40, sv=1. oasst1 likewise |

## Still open

- **Mimir** -- `mimir-instruction` licence. 4,947 human-authored rows; now the single best outcome
  from any enquiry.
- **NORA.LLM / LTG-Oslo** -- request the **NorMistral instruct mixture** as a standalone dataset.
  Multi-turn Norwegian built through an Apache-only pipeline that explicitly avoided ChatGPT data;
  released so far only as a model. The only known route to native-ish Norwegian multi-turn data.
- **NB** -- `aurora-sft-open`, with lowered expectations.

## Consequence

Relaxing provenance recovered **17,552 rows** (43,226 vs 25,674) at no cost to the Apache 2.0
release -- a better outcome than going non-commercial would have produced, and without surrendering
commercial use.

**Magpie generation is still required.** 43k rows, much of it templated benchmark data, will not
carry a 27B to Norwegian-first behaviour on its own. Two gaps remain total, and no licence decision
can fix either:

1. **Multi-turn.** No native Norwegian multi-turn source exists at any licence. `NO-ConvAI2` is the
   only sizeable candidate and it is unlicensed MT chitchat.
2. **Free-form reasoning.** No native Norwegian chain-of-thought set exists. Generate with
   Qwen3.8-27B over prompts drawn from the native core (preferred -- avoids translationese exactly
   where fluency matters most), or translate an open-model reasoning set
   (`OpenThoughts3-1.2M` QwQ-32B/Apache, `open-r1/Mixture-of-Thoughts` DeepSeek-R1/MIT).

**Nynorsk** needs explicit treatment: 1,860 native rows, plus Apertium `nob->nno` back-translation
of our cleanest Bokmal items, or native authoring.
