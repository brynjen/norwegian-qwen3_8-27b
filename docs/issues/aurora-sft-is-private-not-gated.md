# aurora-sft-open is private/withdrawn, not gated

The research report lists `NbAiLab/aurora-sft-open` as having an "unverified" license, implying it
is merely undocumented. It is worse than that: **the repository is not accessible at all.**

## Evidence

| Request | Result |
|---|---|
| `GET /api/datasets/NbAiLab/aurora-sft-open` anonymous | HTTP 401, `"Invalid username or password."` |
| Same, with the gpu-box's HF token (user `brynjen`) | `"Repository not found"` |
| `NbAiLab/aurora-sft` (the non-open variant), authenticated | `"Repository not found"` |

`"Repository not found"` under valid auth means private or deleted — **not** a gated repo awaiting
an access request. There is no "Request access" button to press on HF, and existing HF credentials
do not help.

The dataset did exist: `NbAiLab/borealis-27b` still carries the tag `dataset:NbAiLab/aurora-sft` in
its model card metadata. It has since been withdrawn or made private.

## Consequence

The report's suggestion to "bekreft datasettlisens" cannot be actioned through HuggingFace. Obtaining
this data requires contacting Nasjonalbiblioteket directly.

Worth noting for expectations: `borealis-27b` itself is released under `license:other`, and the
report already established that the Borealis *model* licence is "an adaptation of the Apache 2.0
license with additional use-based restrictions". If NB supplies the dataset under similar terms, it
may fail our chosen license track anyway. Ask about the **dataset's** licence explicitly.

## Action

R4 sends the enquiry. Not a blocker — the plan does not depend on this dataset — but it is the single
highest-value external unblock available, since it is the only known human-authored Norwegian
instruction corpus at scale.
