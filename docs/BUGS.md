# Here you have bugs present in the code that are recorded
These are clear and present bugs, small or big. Fill in short text here, a paragraph max for details of what it does/is along with where it can be found in code (link) and how big you think it is. Extraneous text detailing the bug can be placed in docs/bugs/. If a bug is fixed, remove it from the list and any corresponding document.

> These are defects in the code and data premises of
> [the research report](resarch_fine_tune_norwegian_qwen3_8_27b.md). Nothing is implemented yet, so
> "the code" is that document's snippets — they must be corrected before anything is copied out of
> it into the run.

## LoRA target_modules miss 48 of 64 layers
**Critical.** The Fase 2 config targets `q_proj/k_proj/v_proj/o_proj`, which exist only in the 16
`full_attention` layers. The other 48 layers are Gated DeltaNet and use
`linear_attn.{in_proj_qkv,in_proj_z,out_proj}`. As written, three-quarters of the token-mixing
layers get no adaptation at all — and the run would look perfectly healthy while doing it. This is
the most dangerous defect found, because it is invisible at train time and unrecoverable given one
shot at the SFT. Details: [docs/bugs/lora-targets-miss-gated-deltanet-layers.md](bugs/lora-targets-miss-gated-deltanet-layers.md)

## MTP head is at risk of being dropped on merge
**Medium.** *(Corrects an earlier entry: the suspected LoRA leak onto the MTP head was tested and
does not happen.)* transformers does not instantiate an MTP head at all — `Qwen3_5ForConditionalGeneration`
builds only `model` and `lm_head`, so there is nothing for PEFT's suffix matching to hit, and the
vision tower is likewise safe. The real risk is the reverse: the checkpoint's 15 `mtp.*` tensors are
invisible to transformers, so a naive save would silently drop them and break the MTP speculative
decoding that Fase 5 depends on. Unsloth's copy-and-overwrite merge should preserve them, but that
is a prediction from source reading, not a verified fact — R3 checks it.
Details: [docs/bugs/mtp-head-dropped-on-merge.md](bugs/mtp-head-dropped-on-merge.md)

## aya_dataset contains zero Norwegian rows
**Critical.** `CohereLabs/aya_dataset` is Table A's only human-authored Norwegian source and funds
the 30% Norwegian allocation in the Fase 2 mixture. Its full (non-partial) language statistics show
70 languages — Danish 97, Swedish 1310 — and no Norwegian, Bokmål or Nynorsk entry of any kind. The
allocation is unfunded and the mixture ratios cannot be carried forward.
Details: [docs/bugs/aya-dataset-has-no-norwegian.md](bugs/aya-dataset-has-no-norwegian.md)

## FastLanguageModel is the wrong loader entry point
**Medium.** Success criterion F0 calls `FastLanguageModel.from_pretrained`, but Unsloth's loader
classifies `Qwen3_5ForConditionalGeneration` as a VLM and its source says such families "would load
random weights, so keep the full model (use FastVisionModel)". Surfaces immediately rather than
silently, but F0 as written tests the wrong call.
Details: [docs/bugs/wrong-unsloth-loader-entry-point.md](bugs/wrong-unsloth-loader-entry-point.md)

## FP8 recipe: unnecessary calibration and a dead ignore rule
**Low.** The recipe prescribes a 512-sample calibration mix, but `FP8_DYNAMIC` uses static weight
scales and dynamic per-token activation scales and needs no calibration passes (it is required only
for the optional NVFP4 path). Separately `re:.*mlp.gate$` targets an MoE router that does not exist
in this dense model. Neither breaks the output, but together they show the recipe was adapted from
an MoE config. Details: [docs/bugs/fp8-recipe-minor-defects.md](bugs/fp8-recipe-minor-defects.md)
