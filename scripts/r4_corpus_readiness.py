"""R4 -- verify every Norwegian CPT corpus is actually downloadable before the SSD arrives.

See docs/data_sources.md

For each corpus: resolve the repo, read its licence, size the Norwegian slice with the correct
path prefix, and byte-range-fetch one real file to prove the bytes are reachable with our token.
Catches gating, auth and wrong-prefix problems now rather than mid-download.
"""
import json, urllib.request, urllib.error, re, collections, os, sys

TOKEN_PATH = os.path.expanduser("~/.cache/huggingface/token")
TOK = open(TOKEN_PATH).read().strip() if os.path.exists(TOKEN_PATH) else None

# (repo, path prefixes for the Norwegian slice or None for whole repo, note)
CORPORA = [
    ("mimir-project/mimir-core",                    None,                         "largest; NO licence tag"),
    ("HPLT/HPLT2.0_cleaned",                        ["nob_Latn/", "nno_Latn/"],   "repo is 25.5 TB / 171 langs -- NEVER fetch bare"),
    ("HuggingFaceFW/fineweb-2",                     ["data/nob_Latn/", "data/nno_Latn/"], "skip the *_removed dirs (filtered-out docs)"),
    ("uonlp/CulturaX",                              ["no/"],                      "NO licence tag; mC4/OSCAR terms. Only no/ -- see the vi/ scan note in docs/data_sources.md"),
    ("NbAiLab/NCC",                                 None,                         "National Library curated"),
    ("danish-foundation-models/norwegian-dynaword", ["data/"],                    "CC0, curated, actively maintained -- best licence"),
    ("NbAiLab/NPSC",                                None,                         "CC0 speech transcripts -- spoken register"),
]


def api(url):
    req = urllib.request.Request(url)
    if TOK: req.add_header("Authorization", "Bearer " + TOK)
    try:
        return json.load(urllib.request.urlopen(req, timeout=120))
    except Exception as e:
        return {"error": str(e)}


def fetchable(repo, fname):
    """Byte-range GET on one real file: proves the bytes are reachable, downloads ~1 KB."""
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{urllib.parse.quote(fname)}"
    req = urllib.request.Request(url, headers={"Range": "bytes=0-1023"})
    if TOK: req.add_header("Authorization", "Bearer " + TOK)
    try:
        return len(urllib.request.urlopen(req, timeout=60).read()) > 0, ""
    except urllib.error.HTTPError as e:
        return False, f"HTTP {e.code}"
    except Exception as e:
        return False, type(e).__name__


import urllib.parse
print(f"token: {'present' if TOK else 'ABSENT'}\n")
print(f"{'corpus':46s} {'licence':12s} {'GB':>8s}  {'gated':>6s}  fetch")
print("-" * 92)
grand = 0.0
rows = []
for repo, prefixes, note in CORPORA:
    d = api(f"https://huggingface.co/api/datasets/{repo}?blobs=true")
    if "error" in d:
        print(f"{repo:46s} {'-':12s} {'-':>8s}  {'-':>6s}  UNAVAILABLE {d['error'][:24]}")
        rows.append((repo, None, None, "UNAVAILABLE")); continue
    lic = "|".join(t.split(":", 1)[1] for t in d.get("tags", []) if t.startswith("license:")) or "(none)"
    gated = str(d.get("gated"))
    sel = [s for s in d.get("siblings", [])
           if prefixes is None or any(s["rfilename"].startswith(p) for p in prefixes)]
    sel = [s for s in sel if "_removed/" not in s["rfilename"]]
    gb = sum(s.get("size", 0) or 0 for s in sel) / 1e9
    big = max((s for s in sel if (s.get("size") or 0) > 0), key=lambda s: s["size"], default=None)
    ok, why = fetchable(repo, big["rfilename"]) if big else (False, "no sized file")
    grand += gb
    print(f"{repo:46s} {lic:12s} {gb:8.2f}  {gated:>6s}  {'OK' if ok else 'FAIL ' + why}")
    rows.append((repo, lic, gb, "OK" if ok else "FAIL " + why))

print("-" * 92)
print(f"{'TOTAL Norwegian CPT corpora':46s} {'':12s} {grand:8.2f} GB")
print(f"\nBudget for the SSD: ~{grand:.0f} GB raw, and tokenised/packed copies typically need")
print(f"a similar amount again -- size for ~{grand*2/1000:.1f} TB to work comfortably.")
bad = [r for r in rows if r[3] != "OK"]
if bad:
    print(f"\n{len(bad)} corpus/corpora NOT ready:")
    for r in bad: print(f"  - {r[0]}: {r[3]}")
    sys.exit(1)
print("\nAll corpora resolve and are byte-fetchable with the current token.")
