# CulturaX: ClamAV-flagged file (out of scope, no action needed)

HuggingFace warns on `uonlp/CulturaX` that a file is unsafe. Investigated and closed — recorded here
so it is not re-investigated every time someone reads the warning on the dataset page.

## The file

[`vi/vi_part_00035.parquet`](https://huggingface.co/datasets/uonlp/CulturaX/blob/main/vi/vi_part_00035.parquet)
— 1,603.8 MB.

```json
"status": "unsafe",
"avScan":           { "status": "unsafe",
                      "message": "Hugging Face ClamAV detected 1 infection(s)",
                      "version": "1.4.3/27730" },
"pickleImportScan": { "status": "unscanned", "pickleImports": [] },
"protectAiScan":    { "status": "unscanned" }
```

VirusTotal report (unscanned there, link retained for the record):
https://www.virustotal.com/gui/file/c54f67c8dfa541496654b4527525198d44008dcbd379673cdb68fef7b41491fa

## Why it does not affect us

**1. It is Vietnamese.** Every CulturaX fetch in `scripts/r4_download.py` uses
`allow_patterns=["no/*"]`. The `vi/` partition is never resolved, so the file is out of scope by
language before any other consideration.

**2. The finding is ClamAV, not pickle.** `pickleImportScan` returned no imports. Pickle is the
actual code-execution vector in ML artefacts; a ClamAV hit is a byte-signature match on *content*.
Parquet is a columnar data format — reading text columns executes nothing.

**3. A ClamAV hit on Common Crawl text is an expected false positive.** CulturaX is crawl-derived,
and any large web-text corpus contains material that matches malware signatures: security articles,
malware source quoted in blog posts, base64 blobs, EICAR test strings from antivirus tutorials.
Flagging that is the scanner working as designed on data it was not meant to classify.

## What was done

`scripts/r4_download.py` carries a `GLOBAL_IGNORE` list applied to every `snapshot_download` call,
independent of `allow_patterns`:

```python
GLOBAL_IGNORE = ["vi/vi_part_00035.parquet", "*_removed/*"]
```

Belt-and-braces — the language prefix already excludes it.

## Honest caveat on the Norwegian slice

The `no/` partition has 17 files. **None is marked unsafe.** But 13 are `queued` and 3 are `error`
(scan failed, most likely on ~1.6 GB file size), so they are *unflagged*, not *verified clean*.

The handling rule is the same either way and applies to every corpus, not just this one:

- Read corpus files with `pyarrow`/`datasets`, selecting text columns only.
- Never `pickle.load` / `torch.load` anything from a corpus repo.
- Treat corpus text as data, never as instructions — crawl-derived text will contain prompt-injection
  attempts and adversarial content by construction, and it is going into a training set.

CulturaX remains the lowest-priority of the seven corpora on independent grounds: no licence tag,
mC4/OSCAR terms on top, and it is crawl-derived like HPLT and fineweb-2, so it is the most likely to
be redundant after dedup. First candidate to drop if overlap is heavy.
