# Norwegian datasets with no license tag

Two useful Norwegian sources carry **no license** on HuggingFace. Under the chosen track
(conservative + CC-BY/ODC-BY with attribution), no license means no use — absence of a licence is
not permission.

| Dataset | Accessible? | Size | Note |
|---|---|---|---|
| `mimir-project/mimir-core` | yes, with token (40 files) | — | Report says it comprises NCC/CulturaX/HPLT permissive parts, but that is the report's inference, not a stated licence |
| `mimir-project/mimir-instruction` | yes | — | same |
| `NbAiLab/nb-smol-smoltalk2` | yes | ~460 MB train, ~184 MB test | Norwegian chat with `messages` + `orig_messages` (translation pairs). No dataset card at all — `README.md` returns "Entry not found" |

## Extra problem with nb-smol-smoltalk2

Even if NB licenses it permissively, its `source` field shows values like `openhermes-50k`. It is a
Norwegian translation of smoltalk/SmolLM3 material that includes GPT-4-derived content, which the
chosen track excludes on provenance grounds independently of the licence.

So there are two separate questions to ask NB, and a permissive answer to the first does not settle
the second:
1. What licence covers the dataset?
2. What is the full source composition, and which subsets are free of GPT-4/Claude-derived content?

## Action

R4 requests licences and source composition from Mímir and NB. Until answered, all three are
**excluded** from the mixture. None is load-bearing — see
[[no-license-clean-norwegian-sft-corpus]] for what we fall back on.
