"""Part 2 - Scalable scoring pipeline.

Pipeline for a conversation:
  1. RETRIEVE  : select a small relevant subset of facets from the catalogue
                 (BM25 lexical default; embeddings optional). ~top-k by score.
  2. GATE      : split retrieved facets into scoreable (conversation_observable)
                 and forced-abstain (non-observable) sets.
  3. BATCH     : group scoreable facets into small compact prompt batches
                 (by facet_type) so no prompt carries the whole catalogue.
  4. SCORE     : send one call per batch to a <=16B open-weight model with
                 strict JSON, ordinal anchors, and an explicit abstain option.
  5. PARSE     : robust schema validation; never crash on malformed output.
  6. MERGE     : combine scored + forced-abstain + missing into one result set,
                 each with status/score/confidence/reason.

Only the retrieved subset is scored; the pipeline scales conceptually to
5,000+ facets (see DECISIONS.md) because retrieval cost is sub-linear and
batching bounds prompt size.
"""

from __future__ import annotations

import csv
import os

from models import ModelResult, OpenAICompatModel, MockModel
from retrieval import load_or_build_index, FacetIndex

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENRICHED_CSV = os.path.join(ROOT, "data", "enriched_facets.csv")
INDEX_CACHE = os.path.join(ROOT, "data", "facets_index.pkl")

BATCH_MAX = 8  # compact batches: facets per LLM call

ORDER_LABELS = "1=very_low 2=low 3=moderate 4=high 5=very_high"

SYSTEM_PROMPT = (
    "You are a careful scoring engine for psychological/personality facets.\n"
    "Given a short conversation and a few facet definitions, score ONLY what the "
    "conversation text actually supports.\n"
    f"Ordinal scale: {ORDER_LABELS}.\n"
    "Rules:\n"
    "- If the conversation gives no support for a facet, return "
    "\"status\": \"insufficient_evidence\" with score null. NEVER invent a score, "
    "diagnosis, lab value, or external fact.\n"
    '- Only the fields listed may be present; every facet in the request must be answered.\n'
    'Return JSON: {"scores":[{"facet_id":..., "score":1-5|null, "status":"scored|insufficient_evidence|not_observable", "confidence":0-1, "reason":"short evidence"}]}'
)


def build_user_prompt(conversation: list[dict] | str, items: list[dict]) -> str:
    if isinstance(conversation, str):
        conv_text = conversation
    else:
        conv_text = "\n".join(f"{t.get('role','?')}: {t.get('text','')}"
                              for t in conversation)
    lines = ["# Conversation", conv_text, "", "# Facets to score (answer ALL):", ""]
    for i, it in enumerate(items, 1):
        lines.append(
            f"{i}. facet_id {it['facet_id']}: \"{it.get('raw_facet','')}\" "
            f"(type {it['facet_type']}); low anchor: "
            f"{it.get('scoring_anchor_low','')}; high anchor: "
            f"{it.get('scoring_anchor_high','')}."
        )
    return "\n".join(lines)


def batch_items(items: list[dict], size: int = BATCH_MAX) -> list[list[dict]]:
    """Group scoreable facets into compact batches, grouping by facet_type."""
    by_type: dict[str, list[dict]] = {}
    for it in items:
        by_type.setdefault(it.get("facet_type", "misc"), []).append(it)
    batches: list[list[dict]] = []
    current: list[dict] = []
    for grp in by_type.values():
        for it in grp:
            current.append(it)
            if len(current) >= size:
                batches.append(current)
                current = []
    if current:
        batches.append(current)
    return batches


class ScoringPipeline:
    def __init__(self, index: FacetIndex | None = None,
                 model=None, k: int = 12, retrieval: str = "bm25") -> None:
        self.index = index or load_or_build_index(ENRICHED_CSV, INDEX_CACHE)
        self.model = model or MockModel()
        self.k = k
        self.retrieval = retrieval

    def score_conversation(self, conversation,
                           topk: int | None = None) -> list[dict]:
        """Run the full pipeline and return a list of result dicts."""
        topk = topk or self.k
        if isinstance(conversation, list) and conversation:
            query = " ".join(t.get("text", "") for t in conversation)
        elif isinstance(conversation, str):
            query = conversation
        else:
            query = str(conversation)

        # 1. retrieve
        retrieved = self.index.search(query, k=topk, method=self.retrieval)

        # 2. gate
        scoreable, forced_abstain = self.index.gate(retrieved)

        # 3+4+5. score scoreable facets in compact batches
        scored: list[ModelResult] = []
        batches = batch_items(scoreable, BATCH_MAX)
        for batch in batches:
            user = build_user_prompt(conversation, batch)
            try:
                res = self.model.score_batch(SYSTEM_PROMPT, user, batch)
            except Exception as e:  # model/network error must not kill one turn
                res = [ModelResult(str(it["facet_id"]), "insufficient_evidence",
                                   None, 0.0, f"Model call failed: {e}")
                       for it in batch]
            scored.extend(res)

        by_id = {str(r.facet_id): r for r in scored}

        # 6. merge with forced abstentions
        results = []
        for it in retrieved:
            rid = str(it["facet_id"])
            if rid in by_id:
                r = by_id[rid]
                results.append({
                    "facet_id": rid,
                    "facet": it.get("raw_facet", ""),
                    "facet_type": it.get("facet_type", ""),
                    "conversation_observable": it.get("conversation_observable"),
                    "status": r.status,
                    "score": r.score,
                    "confidence": round(float(r.confidence or 0.0), 3),
                    "reason": r.reason,
                    "retrieval_score": it.get("retrieval_score"),
                })
            else:
                # already in forced_abstain (non-observable) or dropped
                obs = it.get("conversation_observable")
                if obs and str(obs).lower() == "true":
                    results.append({
                        "facet_id": rid, "facet": it.get("raw_facet", ""),
                        "facet_type": it.get("facet_type", ""),
                        "conversation_observable": True,
                        "status": "insufficient_evidence", "score": None,
                        "confidence": 0.0,
                        "reason": "Facet retrieved but not returned by model.",
                        "retrieval_score": it.get("retrieval_score"),
                    })
                else:
                    results.append({
                        "facet_id": rid, "facet": it.get("raw_facet", ""),
                        "facet_type": it.get("facet_type", ""),
                        "conversation_observable": False,
                        "status": "not_observable", "score": None,
                        "confidence": 0.0,
                        "reason": it.get("abstention_reason", "non-observable facet"),
                        "retrieval_score": it.get("retrieval_score"),
                    })
        return results
