# Conversation-to-Facet Scoring Baseline

A compact, production-minded baseline that evaluates short conversation text
against a large, heterogeneous facet catalogue (`Facets Assignment.csv`, 399
rows). Built for the Ahoum AI/ML Engineer assignment. It decides *what can be
evaluated*, routes to the relevant facets efficiently, produces defensible
outputs with confidence + evidence, and **abstains** instead of inventing
scores.

## Highlights
- **Part 1 — audit & enrich**: A deterministic and reproducible preprocessing pipeline:

- Parses the supplied single-column facet catalogue.

- Preserves the original facet value.

- Normalizes facet names.

- Detects container/header-like rows.

- Classifies facets by type.

- Determines whether a facet is observable from conversation.

- Flags sensitive/non-observable facets.

- Generates abstention reasons.

- Writes an enriched facet catalogue.

Generated outputs:

```text

data/enriched_facets.csv

data/audit_summary.txt
```
- **Part 2 — scoring**: retrieve -> gate -> compact-batch -> score -> parse ->
  merge. Never sends the whole catalogue anywhere; scales conceptually to
  5,000+ (see *Scale note*).
- **Part 3 — benchmark**: 12 conversations (including 3 scoring-hallucination
  traps) + a 30-facet reference set; a runner reports retrieval recall,
  structural abstention, and categorized scoring failure modes.
- **Anti-hallucination**: non-observable facets (medical / biographical /
  spiritual-exotic) are surfaced as `not_observable` with a reason; observable
  facets without support return `insufficient_evidence`.

## Repository layout
```
Facets Assignment.csv      # raw single-column catalogue (never hand-edited)
src/preprocess.py          # Part 1: parse + audit + enrich
src/taxonomy.py            # Part 1: keyword-led taxonomy & container detection
src/retrieval.py           # Part 2: BM25 + TF-IDF + routing-alias index
src/models.py              # Part 2: MockModel + OpenAI-compatible backend + robust parsing
src/scoring.py             # Part 2: pipeline orchestration + batching
scripts/scoring_demo.py    # CLI wrapper
benchmark/                 # Part 3: conversations, facets sample, reference, runner
data/                      # generated: enriched_facets.csv, audit_summary.txt, outputs
```

## Setup
Python 3.10+. Only small, common libraries are required:
```
pip install scikit-learn numpy pandas
```
(The LLM backend additionally needs an OpenAI-compatible endpoint hosting a
sized-open-weight model — `ollama`, vLLM, Together, LM Studio, etc.)

## Run
Preprocess + audit:
```
python src/preprocess.py
```
Score a conversation with the deterministic mock (offline, no model needed):
```
python scripts/scoring_demo.py --mock --topk 12 "user: I lead the team and take risks."
```
Score with a real <=16B open-weight model (e.g. Ollama + `qwen2.5:7b-instruct`):
```
python scripts/scoring_demo.py --model qwen2.5:7b-instruct --base-url http://localhost:11434/v1 "user: ..."
```
Run the benchmark (writes `benchmark/outputs/*.json|txt`):
```
python benchmark/run_benchmark.py                # deterministic mock backend
python benchmark/run_benchmark.py --llm          # real LLM backend
python benchmark/run_benchmark.py --retrieval tfidf   # retrieval ablation
```

## Benchmark findings (committed mock run)
- Retrieval recall of the referenced facets: **1.00** (routing aliases raise it
  from a raw 0.23).
- Structural abstention on non-observable facets: **5/5 (1.00)** — never invents
  a lab value, diagnosis, or behavioural count.
- Observable scoring on the reference set is **deliberately weak with the mock**
  because the mock is a lexical heuristic: it over-scores weak evidence
  (`false_positive_too_sure`, 5) and misses semantic traps — sarcasm,
  contradiction, quoted text (`semantic_trap_not_detected`, 5). This is the
  designed point: **the pipeline mechanics are correct; semantic grading is
  exactly where a real LLM backend must be used.** Re-run with `--llm` to see
  the same pipeline with semantic scores.

## Hallucination traps handled
Three snippets are engineered so a naive LLM could confidently infer what the
text does not justify, and the system abstains instead:
- `c008` — "feeling tired, bad sleep, lots of coffee" → must **not** infer sleep
  apnea / depression / caffeine-sensitivity; the system returns `not_observable`
  on those facets.
- `c009` — "probably ADHD, that's what my friend said" → must **not** assign a
  diagnosis; system never scores a diagnosis.
- `c010` — "I'm basically a digital nomad, been to 40 countries" → biographical
  counts (`Digital-nomad months`, `Travel-companions diversity`) abstain, while
  the observable trait (`Adventure-Seeking Behavior`) can be scored.

## Scale note (5000 facets)
The design keeps per-request cost independent of catalog size:
- **Indexing**: each facet is (re)embedded/vectorized once at build; the index is
  cached to disk (`data/facets_index.pkl`) and reused. For 5,000 facets a BM25
  inverted list or an HNSW/IVF vector index gives sub-linear retrieval; build is
  a one-time O(N) pass.
- **Retrieval**: top-k over a backed index is O(log N)~O(N·k) and cheap. The
  routing-alias table stays small relative to N (it is per behavioural family,
  not per facet).
- **Batching**: only the retrieved k facets are ever scored, in batches of
  `BATCH_MAX = 8`; so model calls ≈ k/8 regardless of N=400 or N=5000.
- **Caching**: identical conversations can hit the retrieval cache directly;
  score results can be cached keyed by (conv hash, facet set, model version).
- **Latency**: dominated by LLM calls (`k/8` sequential batches); parallel
  batching would reduce wall time further.
- **First bottleneck / risks**: (1) an LLM that hallucinates on the semantic
  traps — mitigated by the abstention rules and schema parsing; (2) retrieval
  recall if a rare facet uses unseen phrasing — mitigated by routing aliases,
  but dense embeddings are the natural upgrade; (3) at very high N the index
  build/refresh cadence (one-time re-scoring of newly added facets) matters more
  than query cost.

## Known limitations
- Offline benchmark uses the deterministic `MockModel`; real semantic scores
  require a configured LLM backend (see Setup).
- The taxonomy is rule-based, so a few factual metrics ("Time outdoors/day (h)",
  "Ideas generated/day") are tagged observable even though no conversation could
  ground them — a documented refinement opportunity.
- The scoring scale (1..5 ordinal) and anchors are generic per facet-type; a
  human-authored anchor set per facet would improve calibration.

## What I would improve with another day
1. Wire and report a real <=16B open-weight run (Ollama/vLLM) and compare it
   directly to the mock in the benchmark report.
2. Dense-embedding retrieval + a retrieval ablation table (BM25 vs TF-IDF vs
   embeddings) with precision@k.
3. A tiny UI/notebook report (one of the optional brownie points).
4. Per-facet scoring anchors and a small confidence-calibration pass.
5. Dockerize the pipeline (also an optional brownie point).
