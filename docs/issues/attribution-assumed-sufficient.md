# "Attribution suffices" — an assumption, not a resolution

The user directed that we assume attribution in the model card discharges the licence obligation, and
settle the details later. Data has been downloaded on that basis. This file exists so the assumption
stays visible rather than becoming an unexamined fact.

## What rests on it

| Rows | Dataset | Actual status |
|---:|---|---|
| 282,596 | `NorGLM/NO-ConvAI2` | licence "unknown"; upstream ConvAI2/PersonaChat terms govern |
| 51,942 | `NbAiLab/norwegian-alpaca` | **NC upstream** — Stanford Alpaca is `cc-by-nc-4.0` |
| ~460 MB | `NbAiLab/nb-smol-smoltalk2` | **no licence tag at all** |
| 4,947 | `mimir-project/mimir-instruction` | **no licence tag at all** |
| 467 | `NorGLM/NO-Multi-QA-Sum` | `cc-by-nc-sa-4.0` — NC **and** ShareAlike |
| small | `NorGLM/NO-Alpaca-Plus` | `cc-by-nc-sa-4.0` |

## Where the assumption is strong, and where it is weak

**Strong for CC-BY / ODC-BY.** Attribution is literally the whole obligation. This was already our
position and needs no assumption.

**Defensible for the unlicensed sets** (`mimir-instruction`, `nb-smol-smoltalk2`). The widely-held
position — and the research report's own framing — is that training-data licences do not bind model
weights, and that attribution in the model card is the appropriate discharge. Broad lab practice
(Gemma, Aya, Tulu, Molmo) supports it. But absence of a licence is not a grant, so this is a risk
position rather than a clean one. Resolvable by simply asking: see the enquiry list in
[[../tasks/R4-data-readiness]].

**Weakest for NC and ShareAlike.** These are not attribution terms:
- **NC** restricts *commercial use*, and no amount of attribution satisfies it. `norwegian-alpaca` is
  51,942 rows — the largest single item resting on this assumption — and it also carries
  text-davinci-003 provenance.
- **SA** requires derivative works under the *same licence*, which is incompatible with an Apache 2.0
  release by construction. `NO-Multi-QA-Sum` is only 467 rows, so little is lost by dropping it.

## Recommendation when the details are revisited

Split the decision rather than taking it as one block:

1. **Keep** anything CC-BY/ODC-BY — no assumption needed.
2. **Keep** the unlicensed sets if NB/Mimir confirm, or if you accept the data-licence-vs-weight-
   licence position knowingly. Ask first; it is a free question.
3. **Reconsider `norwegian-alpaca`.** It is the biggest exposure *and* the weakest data we hold —
   davinci-003, machine-translated, 2023 vintage, single-turn. If Magpie generation covers the volume,
   dropping it removes the largest licence risk at almost no quality cost.
4. **Drop the NC-SA items.** 467 rows plus a fragment is not worth a ShareAlike argument on a public
   Apache 2.0 release.

Nothing here blocks progress — the data is downloaded and the mixture can be built. The decision is
needed before the weights are published, not before training.
