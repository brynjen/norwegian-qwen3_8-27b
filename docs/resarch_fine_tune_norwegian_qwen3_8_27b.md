# Handoff v2 — Norsk-tilpasset Qwen3.8-27B (Apache 2.0, ren lisenskjede, vLLM-først)

*Revidert overleveringsdokument som Claude Code kan kjøre topp-til-bunn. Endringer fra v1 er integrert (ikke vedlagt): Fase 1-tabeller erstattet med lisens-ren konservativt spor (pragmatisk spor som tydelig merket valgfritt), Fase 2-blanding justert, ny syn/språk-seksjon (Fase 3), Fase 5 omskrevet vLLM-først, tidsplan oppdatert. Beholdt fra v1: >=75% resonneringsguide, bf16-LoRA-ikke-QLoRA, 500-stegs kalibrering.*

## TL;DR
- **Datalisenser binder normalt IKKE vektlisensen.** Du kan trygt slippe de finjusterte vektene under Apache 2.0 selv om de er trent på CC-BY/ODC-BY-data, forutsatt attribusjon i modellkortet — dette er bred labbpraksis (Gemma 4, Aya). Det konservative sporet bruker likevel kun CC0/Apache/MIT-kilder for en maksimalt forsvarbar kjede.
- **Text-only LoRA på LM-dekoderen PÅVIRKER bildesvar også.** Det frosne synstårnet produserer kun embeddinger; all tekstgenerering går gjennom samme dekoder som vi tuner. Norsk forventes derfor å overføre til bildesvar (Borealis beviser norsk+multimodal fungerer). Fallback hvis upålitelig: engelske bildesvar via systemprompt.
- **vLLM-først:** merge LoRA → bf16-baseline → FP8 for produksjon (hold self_attn, linear_attn/SSM, synstårn og MTP-hode i bf16; kvantiser kun MLP-ene). GGUF/Ollama beholdt som sekundært appendiks.

---

## LICENSING — Juridisk grunnlag og hva du KAN hevde

### Prinsipp: datalisens ≠ vektlisens
Juridisk konsensus per 2026 er at treningsdatas lisens og modellvektenes lisens er separate lag. WCR.LEGAL oppsummerer at spørsmålet «When does a dataset licence bind the model trained on it?» har «No consensus across major jurisdictions». Det er derfor bred praksis at CC-BY- og ODC-BY-data brukes til trening av modeller som slippes under Apache 2.0, med attribusjon i modellkortet snarere enn relisensering av vektene.

Store labber bekrefter praksisen:
- **Gemma 4** (Google, sluppet 2. april 2026; 2B/4B/26B-MoE/31B-dense, 256K kontekst, native multimodal) er den første Gemma under Apache 2.0. Per Wikipedia: «License: Gemma 4: Apache 2.0; Gemma 3 and earlier: Source-available (Gemma Terms of Use)». Dette viser at en multimodal modell trent på blandede kilder slippes rent Apache 2.0.
- **Aya-modellene** (Cohere) slippes Apache 2.0 og er trent på Aya-datasett som selv er Apache 2.0.
- **Creative Commons' egen veiledning** («Using CC-licensed Works for AI Training», © 2025, CC BY 4.0) sier at BY-attribusjon for trening kan oppfylles ved en enkel lenke: «attribution could be a simple link to the source of the dataset used to train the model. For example, 'Training data from the LAION dataset [link].'» Dokumentet påpeker selv at det «assumes the most restrictive version of the facts and the law … the most conservative approach» — altså er selv den strengeste lesningen tilfredsstilt av en attribusjonslenke.

### Unntak som FAKTISK forplanter seg (unngå i begge spor)
- **CC-BY-NC / NC** (ikke-kommersiell): hold ute av kommersiell Apache-release. `Salesforce/xlam-function-calling-60k` er CC-BY-NC-4.0 → korrekt fjernet i v1.
- **CC-BY-SA / ShareAlike / GPL** (copyleft): kan tvinge samme lisens → unngå. Norsk Wikipedia er CC-BY-SA → ekskludert fra konservativt spor.
- **ND (NoDerivatives)**: forbyr avledet verk.
- **Llama Community License / Gemma Terms** (eldre): flow-down-forpliktelser → unngå datasett/modeller avledet under slike vektlisenser.
- **OpenAI/Anthropic ToS-«taint»**: data generert av GPT-4/Claude bærer leverandørens ToS (typisk «ikke tren konkurrerende modell»). Dette er en KONTRAKTS-forpliktelse på datasettet, ikke copyleft på vektene. Vanlig praksis (Tülu, OpenHermes, Molmo/PixMo) slipper vekter permissivt likevel, men konservativt spor unngår rene GPT-4/Claude-destillerte sett for maksimal forsvarbarhet.

### Hva du KAN hevde ved release
**«Weights released under Apache 2.0.»** Pluss base-modell-attribusjon («built on Qwen») og en datasett-attribusjonsliste i modellkortet. Dette er korrekt og forsvarbart for begge spor.

### Modellkort-tekst (påkrevd NOTICE)
```
This model is built on Qwen3.8-27B (© Alibaba/Qwen Team), released under the
Apache License 2.0. This derivative work is likewise released under the
Apache License 2.0.

Training data attribution:
- HPLT v2 (Norwegian nob/nno) — CC0 1.0
- CohereLabs/aya_dataset (Norwegian subset) — Apache 2.0
- open-thoughts/OpenThoughts3-1.2M — Apache 2.0
- HuggingFaceTB/smoltalk2 (Apache-2.0 subsets only) — Apache 2.0
- glaiveai/glaive-function-calling-v2 — Apache 2.0
- NousResearch/hermes-function-calling-v1 — Apache 2.0
- ise-uiuc/Magicoder-Evol-Instruct-110K — Apache 2.0

[PRAGMATIC additions, only if used — attribution REQUIRED:]
- allenai/tulu-3-sft-mixture — ODC-BY 1.0. Portions subject to third-party
  terms; some subsets non-commercial (filter those out). See source.
- nvidia/OpenCodeInstruct — © NVIDIA, licensed under CC BY 4.0
  (https://creativecommons.org/licenses/by/4.0/legalcode).
- HuggingFaceFW/fineweb-2 (Norwegian) — ODC-BY 1.0; subject to CommonCrawl
  Terms of Use.
```

---

## FASE 0 — Miljø og forutsetninger

Maskin: én NVIDIA RTX PRO 6000 Blackwell (96 GB, sm_120). Fixstars-benchmark bekrefter at dette kortet håndterer Unsloth-finjustering av modeller opptil GPT-OSS-120B og at det slår H100 SXM5 på GPT-OSS-120B ved 300 W mot 700 W. LoRA på 16-bit vekter krever ~56 GB bf16-vekter residente + treningsoverhead — en jobb for 80–96 GB-kort; 96 GB holder. Bruk **bf16-LoRA, IKKE QLoRA** (kvalitetsvalg beholdt fra v1; Yotta Labs bekrefter LoRA-på-16-bit for denne modellen er «an 80GB-card job»).

```bash
pip install unsloth
# offisielle opplastinger: unsloth/Qwen3.8-27B og unsloth/Qwen3.8-27B-GGUF
```

Advarsel (Yotta Labs, 18. aug 2026): Unsloth-støtte for Qwen3.8-27B er «days old»; vision-finjusteringssti for 27B er «Unverified as of this writing … hasn't documented a vision path for the 27B yet». Vi trener uansett **text-only** (synstårn frosset) → ikke blokkerende.

**Suksesskriterium F0**: `FastLanguageModel.from_pretrained("unsloth/Qwen3.8-27B", load_in_4bit=False, dtype=torch.bfloat16)` laster uten OOM; dummy forward på 1 sekvens fungerer.

---

## FASE 1 — Datasett (KONSERVATIVT spor primært)

Roller: (a) norsk CPT-tekst, (b) norsk instruksjon/SFT, (c) engelsk replay for koding/agentisk/funksjonskall/resonnering.

### Tabell A — KONSERVATIVT spor (kun CC0 / Apache-2.0 / MIT / public domain)

| Rolle | HF ID | Lisens | Lisenskjede-begrunnelse |
|---|---|---|---|
| CPT norsk | `HPLT/HPLT2.0_cleaned` (nob_Latn, nno_Latn) | **CC0 1.0** | Kortet har «License: cc0-1.0» og sier: «We license the actual packaging of these text data under the Creative Commons CC0 license ('no rights reserved')» — ingen rettigheter, ren kjede |
| CPT norsk (tale→tekst, valgfri) | `NbAiLab/NPSC` | **CC0 1.0** | CC0-tag; kun ved behov for talestil/muntlig register |
| SFT norsk (menneskeskapt) | `CohereLabs/aya_dataset` (nor-subset) | **Apache 2.0** | «This dataset can be used for any purpose, whether academic or commercial, under the terms of the Apache 2.0 License»; eneste helt menneskeannoterte sett i samlingen (Singh et al. 2024) |
| SFT engelsk-generalist | `HuggingFaceTB/smoltalk2` (KUN Apache-2.0-subsett) | **Apache 2.0** | Kun de nye Qwen3-32B-genererte subsettene kortet eksplisitt merker: «All the new datasets … are licensed under Apache 2.0». Datasettet er TEKST-ONLY (verifisert; ingen syns-del) |
| Resonnering (>=75%) | `open-thoughts/OpenThoughts3-1.2M` | **Apache 2.0** | Tag apache-2.0; traces generert av QwQ-32B (Apache-modell) → ingen OpenAI-ToS-taint |
| Funksjonskall | `glaiveai/glaive-function-calling-v2` | **Apache 2.0** | Sidebar apache-2.0 (README tom; tag verifisert) |
| Funksjonskall/agentisk | `NousResearch/hermes-function-calling-v1` | **Apache 2.0** | Kort: «license: apache-2.0» |
| Koding | `ise-uiuc/Magicoder-Evol-Instruct-110K` | **Apache 2.0** | Relisensiert til apache-2.0 etter at kilden (evol-codealpaca-v1) ble relisensiert |

Merknader (ekskludert fra konservativt spor):
- **`mimir-project/mimir-core` og `mimir-instruction`**: INGEN lisenstag på HF-kortene (verifisert — «No dataset card yet»). Ekskluder til NB/Mímir bekrefter lisens.
- **`NbAiLab/aurora-sft-open`**: kunne IKKE verifiseres som Apache-2.0. Apache-2.0-med-restriksjoner-teksten («an adaptation of the Apache 2.0 license with additional use-based restrictions») gjelder Borealis-MODELLENE, ikke datasettet. Ekskluder til datasettets egen lisens bekreftes.
- **`ise-uiuc/Magicoder-OSS-Instruct-75K`** (MIT): generert av gpt-3.5-turbo → OpenAI-ToS-taint. Kan brukes pragmatisk, men holdes ute av strengeste konservative spor.
- **`teknium/OpenHermes-2.5`**: skaperen kaller det eksplisitt «the FAFO license … various datasets have different licenses, it will be impossible to determine» + primært GPT-4-generert → ekskludert.
- **Norsk Wikipedia** (CC-BY-SA, copyleft) og **CulturaX norsk** (mC4/OSCAR-vilkår) → ekskludert.

### Tabell B — PRAGMATISK spor (VALGFRIE tillegg; ODC-BY/CC-BY med attribusjon)
Legges til Tabell A KUN hvis mer data trengs. Krever NOTICE-attribusjon (se LICENSING). Bredt ansett som Apache-2.0-vekt-kompatibelt når attribusjon gis.

| Rolle | HF ID | Lisens | Attribusjonskrav / merknad |
|---|---|---|---|
| CPT norsk (stor web) | `HuggingFaceFW/fineweb-2` (nob/nno) | **ODC-BY 1.0** | «released under the Open Data Commons Attribution License (ODC-By) v1.0 … subject to CommonCrawl's Terms of Use». Norsk nob/nno er subsett under samme lisens |
| CPT norsk (Mímir-kjerne) | `mimir-project/mimir-core` | Uklar | Bekreft med Mímir før bruk; består av NCC/CulturaX/HPLT-permissive deler |
| SFT norsk (NB) | `NbAiLab/aurora-sft-open` | Uverifisert | Bekreft datasettlisens; open-varianten ekskluderer opphavsrettsbeskyttet avismateriale (skiller seg fra aurora-sft ved 10k avis-tasks) |
| SFT generalist | `allenai/tulu-3-sft-mixture` | **ODC-BY 1.0** | «licensed under ODC-BY-1.0 … different licenses apply to subsets … some … non-commercial» — FILTRER bort NC-subsett (No Robots = CC-BY-NC-4.0), behold Apache/ODC-BY-deler |
| Koding | `nvidia/OpenCodeInstruct` | **CC BY 4.0** | «This dataset is licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0)» |

**Suksesskriterium F1**: alle valgte datasett lastet, radantall logget, lisens-manifest (CSV: id, rolle, lisens, verbatim sitat) generert automatisk og lagret sammen med kjøringen.

---

## FASE 2 — Blandingsforhold og treningskonfig

Justert til konservativ datatilgjengelighet. Behold **>=75% resonneringsvektet innhold** (fra v1).

Foreslått SFT-blanding (konservativt spor):
- **30%** norsk SFT (`aya_dataset` nor + syntetisk norsk, se under)
- **45%** resonnering (`OpenThoughts3-1.2M`) — hoveddriver mot >=75%-målet
- **10%** funksjonskall/agentisk (`glaive-function-calling-v2` + `hermes-function-calling-v1`)
- **10%** koding (`Magicoder-Evol-Instruct-110K`)
- **5%** generalist (`smoltalk2` Apache-subsett)

Resonnering + koding + funksjonskall (med resonneringsspor) ≈ >=75% resonneringsvektet innhold.

### Norsk data-knapphet: to Apache-rene løsninger
1. **Magpie-selv-generering fra Qwen3.8-27B selv.** Qwen3.8-27B er Apache 2.0 **uten ToS-utdatarestriksjoner** — verifisert: kun 27B-varianten er Apache 2.0, mens Qwen3.8-2.4T-A95B-Max har inntektsbetingelser ($50M-terskel). Utdata fra en Apache-2.0-modell kan brukes fritt → generer norske instruksjon/svar-par via Magpie-teknikk. Renest mulig kjede.
2. **Maskinoversettelse av Apache-engelske instruksjonssett til norsk.** VIKTIG lisensvalg for oversetter:
   - **NLLB-200 er CC-BY-NC 4.0 → IKKE kommersielt egnet** (Picovoice: «CC-BY-NC 4.0 license prohibits commercial deployment of NLLB models»). UNNGÅ.
   - **MADLAD-400-modellene er Apache 2.0** (`google/madlad400-3b-mt`: «license: apache-2.0»; modellene Apache 2.0, datasettet ODC-BY). FORETREKK MADLAD, eller Qwen3.8-27B selv, for å bevare ren kjede.

Treningskonfig (bf16-LoRA, kun LM-dekoder):
```python
model = FastLanguageModel.get_peft_model(
    model, r=32, lora_alpha=32, lora_dropout=0.0,
    target_modules=["q_proj","k_proj","v_proj","o_proj",
                    "gate_proj","up_proj","down_proj"],
    # KUN språkmodell-dekoder; synstårn (visual.*) forblir frosset
    use_gradient_checkpointing="unsloth", bias="none",
)
```

### 500-stegs kalibreringskjøring (beholdt fra v1)
Kjør 500 steg først for å verifisere lossnedgang, VRAM-tak, og at norsk begynner å manifestere, før full kjøring.

**Suksesskriterium F2**: 500-stegs kalibrering fullfører uten OOM; loss synker monotont; stikkprøve viser norske svar.

---

## FASE 3 — Syn/språk-interaksjon og valgt synsstrategi (NY SEKSJON)

### Arkitektur-realiteten (svar på brukerens spørsmål)
I Qwen3.8-27B produserer synstårnet **kun bilde-embeddinger**. ALL tekstgenerering — uansett input-modalitet — går gjennom den **samme språkmodell-dekoderen** som vi LoRA-tuner. Derfor: nei, det at vi fryser synstårnet og trener text-only betyr IKKE at modellen ikke kan svare på norsk om bilder. Norsk LoRA på dekoderen påvirker bilde-promptede svar, og modellen vil sannsynligvis beskrive bilder på norsk hvis chat-atferden er norsk.

### Evidens
- **Borealis** (Nasjonalbiblioteket) beviser at norsk + multimodal fungerer med frossen-syn-tekst-tuning: `NbAiLab/borealis-27b` (sluppet 25. mai 2026) er en Image-Text-to-Text-modell «based on google/gemma-3-27b-it, and fine-tuned for Norwegian-centric instruction following» — synskapasitet og norsk atferd sameksisterer med samme type oppskrift. En nyere `NbAiLab/borealis2-26b-a4b-preview` (26B, Image-Text-to-Text, basert på Gemma 4) er også publisert.
- Bred VLM-praksis: LoRA injiseres typisk i språkdekoderens projeksjoner mens frosne synsvekter bevarer multimodal kunnskap (flere arXiv-kilder bekrefter frossen-syn + tekst-LoRA-mønsteret; f.eks. remote-sensing-VLM med frossen Qwen3-VL og LoRA kun i tekst/adaptere).

### Risiko
Text-only SFT UTEN bildedata KAN degradere synsgrunnet instruksjonsfølging (katastrofal glemsel av syns-alignering) i grensetilfeller. Mitigering ved behov: liten engelsk syns-replay. Permissive syns-sett:
- **PixMo** (allenai): ODC-BY 1.0 (pragmatisk; noen subsett har Claude/GPT-genererte deler med ToS).
- **The Cauldron** (HuggingFaceM4): blandede lisenser → sjekk per-subsett.
- **smoltalk2**: TEKST-ONLY (verifisert; ingen syns-del å bruke).
- **LLaVA-Instruct**: GPT-4-generert → ToS-taint → unngå i konservativt spor.

### Valgt strategi (anbefalt, reneste)
1. Tren **text-only**, synstårn frosset.
2. **Evaluer bildesvar på norsk post-SFT** med smoke-tester (5–10 bilder, be om norsk beskrivelse).
3. Hvis degradert: enten (a) **aksepter engelske bildesvar via systemprompt** (brukerens uttalte fallback er akseptabel), eller (b) legg til lite engelsk syns-replay-sett (PixMo-subsett, pragmatisk spor).

Systemprompt-ruting (kontrollerbar fallback):
```
Du er en norsk assistent. Svar alltid på norsk.
For bilde-input kan du svare på engelsk hvis det gir mer presise beskrivelser.
```

Verifisering: Unsloth kan laste Qwen3.8-27B med synstårn for inferens etter text-only LoRA; sammenslått modell **beholder syn** (frosne vekter urørt); vLLM serverer sammenslått modell med syn intakt (qwen3_5 er multimodal i vLLM — «loads a vision tower»).

**Suksesskriterium F3**: sammenslått modell svarer på tekst-prompt på norsk OG på bilde-prompt (norsk eller engelsk per valgt strategi); synskapasitet bekreftet ikke ødelagt.

---

## FASE 4 — Merge og eval

```python
model.save_pretrained_merged("Qwen3.8-27B-nb-merged", tokenizer,
                             save_method="merged_16bit")  # bf16 safetensors, ~56 GB
```
Sammenslåtte bf16-vekter (~56 GB) passer på 96 GB-kortet med begrenset KV-cache. Kjør NorEval-lignende stikkprøver + norsk chat + funksjonskall + kode-smoke.

**Suksesskriterium F4**: merged bf16-modell laster i vLLM; norsk kvalitet ikke dårligere enn kalibreringsmål; syn intakt.

---

## FASE 5 — vLLM-først deployment (PRIMÆR)

### vLLM-støtte for Qwen3.8-27B (qwen3_5-arkitektur)
Verifisert per aug 2026: qwen3_5-familien (hybrid Gated DeltaNet + full attention, synstårn, MTP, 262K kontekst) er støttet i vLLM. Arkitekturen er 64 språklag: 48 Gated DeltaNet linear-attention-lag + 16 full-attention-lag; `attn_output_gate: true`; hidden 5120; ett MTP-lag. GDN er «well-supported by vLLM 0.17+ and stable in production»; NVFP4 krever nyere (0.24.0+ / nightly med ModelOpt). For RTX PRO 6000 sm_120 i WSL2 er workarounds dokumentert (lastloop-ai vllm-blackwell-guide, testet vLLM v0.19.2rc1 på RTX PRO 6000 med MTP; mean acceptance length 3.19, ~73% draft-aksept).

Kjente flagg:
- **`--max-num-seqs 8`** (start på ett kort; opp til 32 hvis minne tillater). Grunn: hver decode-sekvens trenger én Mamba-cache-blokk; standard 1024 overskrider tilgjengelige blokker og aborterer CUDA-graph-capture («max_num_seqs exceeds available Mamba cache blocks» → senk verdien eller hev `--gpu-memory-utilization`). Blackwell-guiden kjører `--max-num-seqs 8` per instans.
- **`--reasoning-parser qwen3`** (thinking-mode / reasoning-content-separasjon). Deaktiver thinking via `--default-chat-template-kwargs '{"enable_thinking": false}'`.
- **`--tool-call-parser qwen3_coder --enable-auto-tool-choice`** (funksjonskall).
- **`--speculative-config '{"method":"mtp","num_speculative_tokens":1}'`** (MTP; n=1 anbefalt ved lav samtidighet — reduserer TPOT; degraderer throughput ved høy samtidighet fordi spekulative tokens spiser KV-kapasitet).
- Syn: multimodal serveres by default; `--limit-mm-per-prompt image=4,video=1` for å begrense per prompt; `--mm-encoder-tp-mode data` kun ved tensor-parallellisme.
- **LoRA-adaptere kan sannsynligvis IKKE serveres direkte** på qwen3_5-hybrid i vLLM ennå → **merging er tryggere** (vi merger uansett).

### Serveringsformater på ett 96 GB-kort
1. **Merged bf16 (~56 GB)** — kvalitetsbaseline. Passer med begrenset KV-cache; realistisk maks-kontekst ~32–64K og lav samtidighet (`--max-num-seqs 8`) pga. KV + Mamba/DeltaNet-state + MTP-scratch (Mamba recurrent-state-slots og spec-dec-scratch reserveres separat fra attention-KV).
2. **FP8 (anbefalt produksjon)** — halverer vektene (~28 GB), frigjør KV-cache for lengre kontekst/mer samtidighet. Blackwell sm_120 har native FP8-tensorkjerner.
3. **NVFP4 (best throughput)** — ~22 GB; krever Blackwell + nyere vLLM. Beste gjennomstrømming (kelnei/Qwen3.8-27B-NVFP4: 21.8 GB, ned fra ~56 GB bf16).

Anbefalt rekkefølge: **merge LoRA → bf16 safetensors → server bf16 for kvalitetsbaseline → kvantiser FP8 (vekter+aktiveringer, attention holdt bf16) for produksjon.**

### FP8-oppskrift (bruk huginnfork-mønsteret på VÅR merged modell)
Kritisk: Qwen3.8-27B setter `attn_output_gate: true`, som fusjonerer output-gate inn i q_proj (gjør q_proj [12288, 5120] istedenfor [6144, 5120]). Halvparten er en multiplikativ per-head-gate; «quantisation error on a multiplicative gate behaves worse than on an additive projection». Kun 16 av 64 lag er full-attention, så self_attn er liten andel — å holde det i bf16 «costs little while removing the riskiest quantisation target». `linear_attn` (Gated DeltaNet/SSM) holdes også i bf16 fordi «quantising the recurrent projections measurably degrades this architecture». MLP-ene leverer nesten all kompresjon.

```python
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor import oneshot

recipe = QuantizationModifier(
    targets="Linear",
    scheme="FP8_DYNAMIC",   # W8A8 dynamisk per-token
    ignore=[
        "re:.*lm_head",
        "re:visual.*", "re:model.visual.*",   # synstårn i bf16
        "re:.*self_attn.*",                   # attn_output_gate-sensitivitet → bf16
        "re:.*linear_attn.*",                 # Gated DeltaNet/SSM recurrent → bf16
        "re:.*mlp.gate$", "re:.*embed_tokens$",
        "re:.*mtp.*",                         # MTP-hode i bf16
    ],
)
oneshot(model="Qwen3.8-27B-nb-merged", recipe=recipe,
        output_dir="Qwen3.8-27B-nb-FP8")
```
Kalibrer på ~512-sample flerkilde-miks (1024 tokens hver), inkludert norsk tekst. For **NVFP4**: samme ignore-liste, W4A16 (FP4-vekter + FP8 E4M3-gruppeskalaer) på kun MLP-ene (huginnfork NVFP4A16-mønster), self_attn/linear_attn/vision/lm_head/MTP i bf16; krever Blackwell + vLLM 0.24.0+/nightly med ModelOpt.

### vllm serve-kommandolinjer

Baseline (merged bf16, tekst+syn, thinking, tool):
```bash
vllm serve ./Qwen3.8-27B-nb-merged \
  --served-model-name qwen3.8-27b-nb \
  --max-model-len 32768 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.92 \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --limit-mm-per-prompt image=4,video=1 \
  --trust-remote-code
```

Produksjon (FP8, MTP, lengre kontekst):
```bash
vllm serve ./Qwen3.8-27B-nb-FP8 \
  --served-model-name qwen3.8-27b-nb-fp8 \
  --max-model-len 131072 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.92 \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1}' \
  --limit-mm-per-prompt image=4 \
  --enable-prefix-caching \
  --trust-remote-code
```
(Merk: prefix-caching for Mamba-cache i «align»-modus er eksperimentelt i vLLM — overvåk.)

**Suksesskriterium F5**: vLLM serverer merged bf16 og FP8; OpenAI-endepunkt svarer; thinking-content separert; funksjonskall parses; bilde-input aksepteres og besvares.

---

## APPENDIX — GGUF/Ollama (SEKUNDÆR, deprioritert)

Behold for lokal enbrukstest.
- **llama.cpp build >= b10450** for Gated DeltaNet CUDA-kjerner.
- **Q4_K_M** eller **Unsloth Dynamic V3.0** (UD-Q4_K_XL ~17.9 GB er Unsloths anbefalte 4-bit; UD-Q8_K_XL ~31.5 GB nær-tapsfri på workstation).
- Separat **mmproj** (synsprojektor) + valgfri **MTP draft-GGUF**.
- Ollama Modelfile:
```
FROM ./Qwen3.8-27B-nb-Q4_K_M.gguf
# mmproj lastes for syn; sett chat-template
PARAMETER temperature 0.6
SYSTEM "Du er en norsk assistent. Svar på norsk."
```
Bruk `unsloth/Qwen3.8-27B-GGUF` som referanse for filstruktur.

---

## TIDSPLAN

| Fase | Oppgave | Estimat (1× RTX PRO 6000, 96 GB) |
|---|---|---|
| 0 | Miljø + last | 0.5 dag |
| 1 | Datasett + lisens-manifest | 1 dag |
| 2 | Blanding + 500-stegs kalibrering | 0.5 dag |
| 2 | Full SFT bf16-LoRA | 1–2 dager |
| 3 | Syn/språk smoke-tester + strategivalg | 0.5 dag |
| 4 | Merge (~56 GB) + eval | 0.5 dag |
| 5 | vLLM bf16-oppsett | 0.5 dag |
| 5 | FP8-kvantisering (llm-compressor, ett kort) | 2–4 timer |
| 5 | NVFP4-kvantisering (valgfri) | 2–4 timer |
| App | GGUF-eksport (valgfri) | 0.5 dag |

**Total kjernebane: ~5–7 dager.**

---

## RISIKO / CAVEATS
- **`mimir-core`/`mimir-instruction` og `aurora-sft-open`** har uklare/uverifiserte datasettlisenser → holdt ute av konservativt spor til bekreftet direkte med Mímir/NB.
- **Unsloth vision-sti for 27B er udokumentert** (aug 2026) — vi trener text-only, så ikke blokkerende; men merk at vision-*trening* (om ønsket senere) ikke er verifisert.
- **vLLM på sm_120/WSL2 krever workarounds**; bare-metal Linux gir +27% decode / +63% multi-stream ifølge Blackwell-guiden og anbefales for produksjon.
- **Mamba/GDN-cache begrenser samtidighet** på ett kort; hold `--max-num-seqs` lav (8) og forvent moderat maks-kontekst i bf16.
- **Katastrofal glemsel av syn** ved ren text-only SFT er mulig → smoke-test, og legg evt. inn liten syns-replay (pragmatisk spor).
- **Datalisens–vektlisens-separasjon er bred praksis, ikke rettskraftig avgjort** i alle jurisdiksjoner (WCR.LEGAL: «no consensus») → konservativt spor gir defensiv margin; pragmatisk spor er godt understøttet av praksis (Gemma 4, Aya, Tülu, Molmo) forutsatt korrekt attribusjon.
- **TurboQuant KV-cache støttes ikke** for hybrid (attention+Mamba) modeller i vLLM → ikke bruk `--kv-cache-dtype turboquant_*`. FP8 KV-cache (`--kv-cache-dtype fp8`) fungerer i NVFP4-oppsett.
- **Qwen3.8-27B er Apache 2.0**, men den større Qwen3.8-2.4T-A95B-Max er IKKE (inntektsbetingelser) — sørg for at all base-modell-referanse peker på 27B-varianten.