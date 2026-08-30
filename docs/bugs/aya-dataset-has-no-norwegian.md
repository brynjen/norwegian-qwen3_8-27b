# aya_dataset contains zero Norwegian rows

**Severity: critical.** The plan's largest single data allocation is funded by an empty set.

## Where

`docs/resarch_fine_tune_norwegian_qwen3_8_27b.md`:
- Fase 1, Tabell A — `CohereLabs/aya_dataset` (nor-subset), described as "eneste helt
  menneskeannoterte sett i samlingen"
- Fase 2 mixture — **30% norsk SFT**
- The model-card NOTICE block

## What is wrong

The dataset has no Norwegian in it. From the HF datasets-server full column statistics for
`language` (`partial: false`, so this is the complete distribution, not a sample):

- 70 languages present
- Danish 97 rows, Swedish 1310 rows, English 3944 rows
- **No Norwegian, Bokmål, or Nynorsk entry of any kind**
- Filtering `language_code` on `nor` / `nob` / `nno` returns nothing

Total dataset is 205,568 rows across those 70 languages. The report's "nor-subset" does not exist.

## Consequence

Table A has no Norwegian instruction data at all once this is removed, and the 30% allocation in the
Fase 2 mixture is unfunded. The mixture ratios cannot be carried forward unchanged.

## Fix

Remove `aya_dataset` from Table A and from the NOTICE. Re-derive the mixture against real measured
Norwegian row counts — see [[../issues/no-license-clean-norwegian-sft-corpus]] for what actually
exists, and R4 for the plan to close the gap.

Note that `HuggingFaceTB/smoltalk2` contains an `aya_dataset_Qwen3_32B_think` subset. That is a
*reasoning-augmented rewrite* of the same source and inherits the same absence of Norwegian — it
does not solve this.
