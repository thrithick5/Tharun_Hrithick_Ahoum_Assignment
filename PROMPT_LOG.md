# PROMPT_LOG.md

Record of AI usage for this assignment. I (the engineering agent) used a
Copilot-style coding assistant to design and implement the pipeline. Everything
below was reviewed and corrected by hand before being committed. The submitted
system is my responsibility, not the tool's.

---

## Design & architecture

**Prompt 1 (design) — the brief text**
> Summarize the constraints and propose a pipeline that does NOT batch-all the
> 400 facets, scales to 5,000+, and abstains rather than inventing scores.

**What was produced/used:** a retrieve -> gate -> batch -> score -> parse ->
merge architecture (Part 2), a rule/taxonomy classifier (Part 1), and a
benchmark plan (Part 3). I adopted this outline wholesale.

**What I changed/rejected:** I rejected an early suggestion to "always return a
score anyway" for unsupported facets — the brief requires explicit abstention.
I also rejected a "Docker-first" emphasis as optional until the core was built.
I made the default backend a deterministic `MockModel` so the entire loop runs
and is testable offline, while still shipping an OpenAI-compatible client for
any <=16B open-weight model.

---

## Implementation points

**Prompt 2 (scope)** — the task to "build it according to the PDF." I turned the
168-ish word brief into a concrete task list and a repository layout
(`src/`, `benchmark/`, `data/`, `scripts/`), then implemented module by module.

**Prompt 3 (abstraction)** — "define a thin model client so we can run a real
LLM or a mock behind one interface." Output: `src/models.py` with `MockModel`
and `OpenAICompatModel`. Kept as-is.

**Prompt 4 (benchmark conversations)** — "give me 10+ snippets covering the
stress cases." Output seeded `benchmark/conversations.py` (clear/ambiguous/
contradictory/quoted/sarcastic/code-switched/low-evidence + 3 hallucination
traps). I edited several snippets to be more clearly self-contained.

---

## What AI got wrong / what I corrected (concrete examples)

**Example A — CSV booleans treated as truthy (data bug)**
The generated gate used `if f.get("conversation_observable")`; since the CSV
stores booleans as strings, `"False"` is truthy and every non-observable facet
was being scored (hexagram facets got `score:5`). I traced this, added a strict
`_istrue()` boolean parser, and re-verified that all non-observable outcomes are
`not_observable`.
- Verification: benchmark run before/after; post-fix 5/5 non-observable checks
  abstained. Recorded in DEBUGGING.md as Issue 1.

**Example B — facet type aliased to a keyword list (crash)**
`MEDICAL_TYPE = MEDICAL` made `facet_type` a list, crashing `anchor_text()` with
`TypeError: unhashable type: 'list'` and silently misgating otherwise. I split
the type strings from the keyword lists and fixed every comparison.
- Verification: `preprocess.py` now runs and non-observable counts are correct.
  Recorded in DEBUGGING.md as Issue 3.

**Example C — naive lexical retrieval (retrieval quality)**
The first pass at retrieval used raw word overlap and the custom BM25 lacked
stopword filtering; a leadership/risk conversation returned six irrelevant
"I Ching" facets. I added stopword-aware tokenization and a routing-alias
table, raising reference retrieval recall from 0.23 to 1.00.
- Verification: benchmark recall metric; recorded in DEBUGGING.md as Issue 2
  and DECISIONS.md as Decision 3.

**Example D — over-confident observable scores from the mock**
The mock initially mapped evidence with a straight line and gave weak/ambiguous
evidence `score:5 confidence:0.99`. I replaced it with a gentler ordinal mapping
so the offline benchmark shows a gradient and discriminable failures, while
still clearly labelling the mock as a heuristic (DECISIONS.md, Decision 4).

---

## What the LLM did NOT do (boundaries I held)
- It never hand-edited the source CSV; preprocessing is scripted
  (`src/preprocess.py`).
- It did not fabricate a live model run; the committed benchmark uses the
  deterministic mock, and the LLM backend is clearly documented as
  configuration rather than pretended output.
- All four documentation files and the git commits were authored and reviewed
  by me; the tool only supplied drafts/suggestions that I edited.
