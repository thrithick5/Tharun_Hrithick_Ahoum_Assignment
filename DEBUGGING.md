# DEBUGGING.md

Two-plus real issues or failed assumptions exposed through testing, each with
symptom, diagnosis, root cause, fix, and how it was verified.

---

## Issue 1: Non-observable facets were being SCORED instead of abstained

**Symptom**
Running the pipeline on a risk/adventure conversation returned `status: "scored",
score: 5` for "761. I Ching hexagram 43 resonance level" — a facet that is
explicitly non-observable and must be abstained. So the forced-abstention gate
was not working.

**Diagnosis**
The `gate()` method split retrieved facets using the condition
`if f.get("conversation_observable")`. The catalogue is read from CSV, so the
field arrives as the **string** `"False"`, which is *truthy* in Python. Every
non-observable facet therefore fell into the "scoreable" bucket.

**Root cause**
Relying on truthiness of a CSV string-bool instead of parsing the boolean. The
data layer stores booleans as strings and the parser didn't coerce them.

**Fix**
Added a strict `_istrue()` converter (`str(v).strip().lower() == "true"`) and
used it in `gate()`. Any other place that gates on CSV booleans routes through
the same helper.

**Verification**
After the fix, all non-observable outcomes in the benchmark are
`status == "not_observable"` (5/5, 100%). Re-ran the demo; hexagram facets now
return `not_observable` with reason `"requires_external_evidence"`.

---

## Issue 2: Custom BM25 retrieval returned absurd "I Ching" matches for any query

**Symptom**
Even for a conversation about leading a team and taking risks, the top BM25 hits
were six "I Ching hexagram N resonance level" facets at near-identical, very
high scores (~9.9), all unrelated.

**Diagnosis**
The custom `BM25Retriever` tokenized with `.lower().split()` — no stopword or
length filtering. The query "I've been..." contributes the token `"i"`. The
hexagram facets all contain `"i"` ("i ching"), `"i"` is rare across the catalog
so its inverse-document-frequency is huge, and a single high-IDF token can
dominate the whole score. Hence `"i"` alone outweighed every meaningful term.

**Root cause**
Inconsistent tokenization between the handwritten BM25 and the scikit TF-IDF
path, and English stopwords leaking into the BM25 index.

**Fix**
Introduced one shared `_tokens()` preprocessor (lowercase, drop stopwords via
`sklearn`'s `ENGLISH_STOP_WORDS`, drop 1–2 char tokens) used by both the BM25
index and its query. Now the two retrieval methods are directly comparable.

**Verification**
Top hits for the leadership/risk query are now genuinely relevant
("Adventure-Seeking Behavior", etc.); no hexagram facet appears. Reference
retrieval recall rose from 0.23 to 1.00 once routing aliases were also added.

---

## Issue 3: `facet_type` surfaced as a list, causing `TypeError: unhashable type: 'list'`

**Symptom**
`preprocess.py` crashed in `anchor_text()` with `TypeError: unhashable type:
'list'` when looking up a scoring anchor by `facet_type`.

**Diagnosis**
`taxonomy.py` early on had `MEDICAL_TYPE = MEDICAL`, i.e., the *string type name*
was aliased to the *keyword list*. So `meta["facet_type"]` was a list, not a
string, and couldn't be used as a dict key or compared against type strings.

**Root cause**
Name collision between the search-keyword constants (`MEDICAL`, `SPIRITUAL`, ...)
and the type identifiers; the type aliases accidentally pointed at the keyword
lists.

**Fix**
Introduced explicit string constants (`MEDICAL_TYPE = "medical_biological"`, ...)
and updated every `if facet_type == ...` branch to compare against them, and the
observability gate to test `facet_type in (MEDICAL_TYPE, ...)`.

**Verification**
`preprocess.py` completes and non-observable counts moved from a bogus 22 to the
expected 102 (57 medical + 16 spiritual + 7 biographical + 22 container rows),
with correct `abstention_reason`s.

---

## Issue 4: Benchmark `ModuleNotFoundError: No module named 'benchmark'`

**Symptom**
`python3 benchmark/run_benchmark.py` imported fine from the source files but
failed at `import benchmark.reference`.

**Diagnosis**
The script added `src` to `sys.path` but not the repository root, so the
`benchmark` package wasn't importable when run by path.

**Root cause**
Running a file inside a package by its file path does not put its parent package
on `sys.path`.

**Fix**
Insert the repo root as well as `src` at the top of `run_benchmark.py`.

**Verification**
Benchmark runs end-to-end and emits `results_mock.json` + `report_mock.txt`.
---
