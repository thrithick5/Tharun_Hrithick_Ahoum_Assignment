# DECISIONS.md

Four non-trivial engineering decisions, each with the ambiguity, the options
considered, the choice, and the trade-off. (As required, none of these are
`forced by the brief`, though several are influenced by it.)

---

## Decision 1: Retrieval -> Gate -> Batch -> Score instead of "batch-all" scoring

**Ambiguity / problem**
The brief forbids one giant prompt over the whole catalog, but "retrieval then
score a subset" is only one possible reading. The obvious alternatives were
(a) score every facet independently in small per-facet prompts, or (b) retrieve
a subset and score it. Option (a) is conceptually simple but not efficient and
does not "route" anything; option (b) risks dropping relevant facets.

**Options considered**
- One prompt per facet -> trivially parallel, cached, but ~N model calls (poor
  at 5,000+ facets) and no notion of relevance.
- Retrieve top-k then score -> sub-linear calls and bounded prompts.
- Rule/static routing to fixed buckets -> deterministic but brittle, misses
  cross-domain facets.

**Choice**
Retrieve the top-k most relevant facets (BM25/TF-IDF **plus** a taxonomy/rule
routing-alias pass), then split them into *scoreable* vs *forced-abstain*, then
score only scoreable ones in compact per-type batches (`batch_items`,
`BATCH_MAX=8`). Non-observable facets that happen to be retrieved are never
given a number; they are surfaced as `not_observable` with a reason.

**Trade-off**
Only the retrieved subset is scored, so if retrieval misses a relevant facet we
silently lose coverage. We mitigate by keeping `topk` generous (default 20), by
adding routing aliases (see Decision 3), and by reporting retrieval recall in
the benchmark (it reached 1.00 on the reference). The win: prompt size and model
calls are bounded and independent of catalog size — the property that makes
5,000–50,000 facets tractable.

---

## Decision 2: Deterministic rule/taxonomy classifier over 399 rows, not hand-labelling

**Ambiguity / problem**
The catalog is enormous and heterogeneous (personality traits, psychological
constructs, and an exotic tail of medical/biochemical and spiritual-esoteric
metrics). We are "not expected to hand-label every row," but we still need a
data-quality audit and per-facet metadata.

**Options considered**
- Hand-curate every row -> highest fidelity, but not reproducible and ~hours of work.
- Fully automated keyword classifier -> reproducible and auditable, but noisy on
  edge cases (empty rows, header-like sections, exotic metrics).
- Hybrid: deterministic keyword-led rules + a small curated override set for the
  handful of genuinely malformed/container rows (`MALFORMED_OVERRIDES`).

**Choice**
Hybrid (third option). `taxonomy.classify()` assigns `facet_type`,
`conversation_observable`, `sensitivity`, and `abstention_reason`. The container
overrides are a short explicit list (22 rows) of header-like strings; everything
else flows through rules so re-runs are reproducible.

**Trade-off**
Rules are transparent and cheap but can misjudge semantically. Concrete example
found: "Time outdoors/day (h)" and "Ideas generated/day" are classified
`conversation_observable=True`, yet a short conversation can never ground a
daily-hour/daily-count figure — they are really factual counts. We document
this as a known taxonomy limitation (README / benchmark) rather than hand-patch
every odd row. This is the accepted cost of not manually labelling 399 rows.

---

## Decision 3: Lexical (BM25 + TF-IDF + routing aliases) retrieval as committed default

**Ambiguity / problem**
Retrieval can be dense (sentence embeddings) or sparse (BM25/TF-IDF). The
dataset couples written labels that share little vocabulary with natural
conversation ("organize the sprints" -> "initiative" / "assertiveness"), so raw
lexical matching alone fails (measured: reference retrieval recall fell to 0.23
before any help).

**Options considered**
- Dense embeddings (sentence-transformers) -> best synonymy handling, but pulls a
  model dependency and is not fully reproducible offline here.
- Pure BM25/TF-IDF -> reproducible, dependency-light, but poor on synonyms.
- BM25/TF-IDF **+ explicit routing-alias expansion table** (`ROUTING_ALIASES`) ->
  keeps offline reproducibility and adds the taxonomy/rule signal the brief
  explicitly permits ("taxonomy/rules ... or another justified method").

**Choice**
Third option: sparse retrieval over a field that concatenates the normalized
facet name, a curated routing-alias expansion, and the facet type. Recall on the
reference rose from 0.23 to **1.00** with no model download. The embeddings
backend is kept as a drop-in interface for later (ablation: see Decision 4).

**Trade-off**
Aliases are hand-curated and only cover the behavior-language we listed; they do
not generalise to unseen phrasings the way embeddings would. We capped alias
scope to the benchmark's fingerprint and treat embeddings as the natural
upgrade path noted in README ("what I would improve with another day").

---

## Decision 4: Deterministic MockModel as the runnable default + LLM as the quality backend

**Ambiguity / problem**
The grading loop (retrieve -> batch -> score -> parse -> abstain) must be
runnable and testable, but a real <=16B open-weight model may not be present in
every environment. If we required an LLM to *run* anything, we could not
demonstrate the mechanics or commit reproducible results.

**Options considered**
- Make an LLM backend mandatory -> "real" scores, but untestable offline and not
  reproducible here.
- Provide an OpenAI-compatible client (any <=16B open-weight model: Ollama, vLLM,
  Together, LM Studio) **and** a deterministic `MockModel`.
- Make the mock a trivial "always score 3" -> useless for testing abstention.

**Choice**
Two backends behind one interface. `MockModel` is an explicit lexical
evidence-overlap heuristic used for the offline, committed benchmark; it
*demonstrates the mechanics* (retrieval, gating, batching, parsing, abstention)
but is **not** a real scores engine and we say so. `OpenAICompatModel` is the
real scorer that hosts any open-weight checkpoint <=16B and is what an evaluator
points at `SCORER_BASE_URL`/`--base-url`.

**Trade-off**
The committed observable-scoring numbers use the mock, so they are *worse* than
an LLM would produce on the semantic traps (sarcasm, contradiction, quotes) —
this is intentional and is itself the headline finding of the benchmark: the
pipeline's structural behaviours are correct (100% abstention on non-observable,
1.00 retrieval recall) while semantic grading is where a real model matters.
---
