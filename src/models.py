"""Model client abstraction + deterministic reference/mock backend.

The pipeline must stay open-weight-friendly (<=16B) and never send the whole
catalogue in one prompt. This module defines a thin `ModelClient` interface;
two backends are provided:

  * `MockModel`  - fully deterministic, no network/model required. It scores by
                   lexical evidence overlap between the conversation and a
                   facet's anchor vocabulary, and *abstains* when there is no
                   matched evidence (never invents numbers). It exists so the
                   whole retrieval->batch->score->parse->abstain loop runs
                   end-to-end offline and is testable. It is NOT a substitute
                   for an LLM scorer and we say so explicitly.

  * `OpenAICompatModel` - thin client for any OpenAI-compatible /v1/chat/
                   completions endpoint hosting an open-weight model (Ollama,
                   vLLM, Together, Groq, LM Studio...). Point it at a <=16B
                   open-weight checkpoint. This is the real scorer used for the
                   committed benchmark scores where a model is available.

Batching: several facets are scored per call (compact prompt); results come
back as JSON. No request ever contains the entire catalogue.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass, field

SCALE = {"1": "very_low", "2": "low", "3": "moderate", "4": "high", "5": "very_high"}


@dataclass
class ModelResult:
    """One scored or abstained facet."""
    facet_id: str | int
    status: str          # "scored" | "insufficient_evidence" | "not_observable"
    score: int | None    # 1..5 when scored
    confidence: float    # 0..1
    reason: str          # short evidence or abstention rationale


# ---------------------------------------------------------------------------
# Deterministic reference/mock backend
# ---------------------------------------------------------------------------
# Small anchor vocabulary used only by the mock to detect *evidence* in text.
# Real scoring quality comes from the LLM backend; the mock is for offline
# verification of the machinery.
EVIDENCE_LEXICON = {
    "risktaking": ["risk", "gamble", "bet", "adventure", "danger"],
    "risk": ["risk", "gamble", "bet", "adventure", "danger"],
    "adventure": ["adventure", "travel", "explore", "thrill", "excite"],
    "openness": ["curious", "explore", "new", "idea", "imagin"],
    "honesty": ["honest", "truth", "lie", "cheat", "frank"],
    "dishonesty": ["lie", "cheat", "dishonest", "hid"],
    "humility": ["humble", "modest", "proud", "boast"],
    "initiative": ["started", "took", "lead", "volunteer", "first", "organize"],
    "selfesteem": ["confident", "worth", "good enough", "doubt myself"],
    "trust": ["trust", "believe", "depend", "rely"],
    "collaboration": ["team", "together", "help", "collaborate", "group", "think it through"],
    "cooperation": ["team", "together", "help", "cooperate", "agree"],
    "perseverance": ["kept", "tried", "didn't give up", "persever", "stuck"],
    "confidence": ["confident", "sure", "certain", "assured"],
    "anxiety": ["anxious", "worry", "nervous", "stressed"],
    "optimism": ["hopeful", "positive", "optimis", "look forward"],
    "empathy": ["feel for", "understand you", "empath", "care about"],
    "leadership": ["lead", "managed", "direct", "organize", "in charge"],
    "assertiveness": ["lead", "told", "stand up", "insisted", "decisions", "spoke up"],
    "unassertiveness": ["avoid confrontation", "say yes", "struggle to speak up", "reluctant"],
    "enthusiasm": ["excited", "love", "passionate", "awesome", "cheerful"],
    "curiosity": ["curious", "wonder", "want to know"],
    "teamwork": ["team", "together", "group"],
    "discipline": ["routine", "every day", "schedule", "disciplined"],
    "creativity": ["idea", "creative", "imagin", "design"],
    "communication": ["talk", "explain", "communicat", "discuss", "speak"],
    "empathetic": ["feel for", "empath", "understand", "care"],
    "patience": ["wait", "patient", "calm", "took my time", "resistance to anger"],
    "sarcasm": ["sarcas", "not really", "ha ha"],
    "orderliness": ["organized", "spreadsheet", "messy", "tidy", "order"],
    "organized": ["organized", "spreadsheet", "schedules", "plan"],
    "competition": ["win", "beaten", "competit", "better than"],
    "warmheartedness": ["care", "kind", "warm", "loyal", "generous"],
    "ethics": ["honest", "fair", "right thing", "moral", "ethics"],
    "depression": ["sad", "hopeless", "low mood", "empty", "no energy"],
    "inattentiveness": ["can't focus", "distracted", "lose focus", "forgetful"],
    "trust in others": ["trust", "guard up", "believe people"],
    "loyal": ["loyal", "for life", "dedicated"],
}


def _evidence_overlap(text: str, normalized: str) -> float:
    """Mock evidence strength in [0,1].

    Computed as a Dice/Jaccard-style overlap between the conversation's content
    tokens and the facet name's content tokens (stopwords and 1-2 char tokens
    dropped), blended with the curated anchor lexicon. Returns 0.0 when there
    is genuinely no lexical support so the mock *abstains* on absent evidence.
    """
    import re as _re
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    tok = _re.compile(r"[a-z0-9]+")
    low = text.lower()

    def content_tokens(s):
        return {t for t in tok.findall(s)
                if t not in ENGLISH_STOP_WORDS and len(t) >= 3}

    conv_toks = content_tokens(low)
    facet_toks = content_tokens(normalized)
    if not facet_toks:
        return 0.0

    # lexicon anchors as an extra nudge for near-synonymy (e.g. confidence/confident)
    anchor_hits = 0.0
    for token in facet_toks:
        if token in EVIDENCE_LEXICON and any(k in low for k in EVIDENCE_LEXICON[token]):
            anchor_hits += 1.0

    lex_overlap = len(conv_toks & facet_toks) / len(facet_toks)
    anchor_frac = min(0.5, anchor_hits / len(facet_toks))
    return min(1.0, lex_overlap * 0.85 + anchor_frac * 0.3)



class MockModel:
    """Deterministic backend - pipeline smoke test / reference, not an LLM."""

    name = "mock(evidence-overlap)"

    def score_batch(self, system: str, user: str, items: list[dict]) -> list[ModelResult]:
        # Extract the conversation from the user prompt for evidence detection.
        conv = user
        results = []
        for it in items:
            norm = it.get("normalized", it.get("raw_facet", ""))
            evidence = _evidence_overlap(conv, norm)
            if evidence < 0.10:
                results.append(ModelResult(
                    facet_id=it["facet_id"], status="insufficient_evidence",
                    score=None, confidence=0.0,
                    reason="No lexical support in the conversation for this facet.",
                ))
            else:
                score = _mock_to_ordinal(evidence)
                results.append(ModelResult(
                    facet_id=it["facet_id"], status="scored", score=score,
                    confidence=min(0.99, 0.25 + evidence),
                    reason=f"Evidence-overlap heuristic reached {evidence:.2f}.",
                ))
        return results


def _mock_to_ordinal(evidence: float) -> int:
    """Gentle, non-saturating mapping from evidence to the 1..5 ordinal.

    Weak evidence (~0.15) -> 2, moderate (~0.4) -> 3, strong (~0.9) -> 5.
    A plain linear map saturates at 5 far too easily; we soften so the mock
    produces a usable gradient instead of scoring everything at max.
    """
    if evidence < 0.15:
        return 1
    if evidence < 0.30:
        return 2
    if evidence < 0.50:
        return 3
    if evidence < 0.75:
        return 4
    return 5


# ---------------------------------------------------------------------------
# OpenAI-compatible backend (hosts any <=16B open-weight model)
# ---------------------------------------------------------------------------
class OpenAICompatModel:
    """Lightweight OpenAI-compatible chat client (no SDK dependency)."""

    def __init__(self, base_url: str | None = None, api_key: str = "",
                 model: str = "qwen2.5:7b-instruct", temperature: float = 0.0,
                 timeout: int = 120) -> None:
        self.base_url = (base_url or os.environ.get("SCORER_BASE_URL",
                          "http://localhost:11434/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("SCORER_API_KEY", "ollama")
        self.model = model or os.environ.get("SCORER_MODEL", "qwen2.5:7b-instruct")
        self.temperature = temperature
        self.timeout = timeout
        self.name = f"llm:{self.model}"

    def _chat(self, messages: list[dict]) -> str:
        body = json.dumps({
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": 1200,
            "stream": False,
        }).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=body, headers={"Content-Type": "application/json",
                                "Authorization": f"Bearer {self.api_key}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]

    def score_batch(self, system: str, user: str, items: list[dict]) -> list[ModelResult]:
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        raw = self._chat(messages)
        return parse_batch_json(raw, items)


# ---------------------------------------------------------------------------
# Robust JSON parsing of a scored batch
# ---------------------------------------------------------------------------
def parse_batch_json(raw: str, items: list[dict]) -> list[ModelResult]:
    """Parse a batch JSON response and convert to ModelResult list.

    Malformed output must never crash the pipeline: we attempt several extractions,
    fall back to per-item not-scored statuses, and clamp scores to 1..5.
    """
    text = raw.strip()
    # 1) try to find a JSON array / object anywhere in the response
    candidates = []
    m = re.search(r"\[[\s\S]*\]", text)
    if m:
        candidates.append(m.group(0))
    m2 = re.search(r"\{[\s\S]*\}", text)
    if m2:
        candidates.append(m2.group(0))

    parsed = None
    for cand in candidates:
        try:
            parsed = json.loads(cand)
            break
        except json.JSONDecodeError:
            continue

    if parsed is None:
        return _all_insufficient(items, f"Unparseable model output: {text[:120]!r}")

    # Normalize to a list of records
    records = parsed if isinstance(parsed, list) else parsed.get("scores", [parsed])
    by_id = {}
    for rec in records:
        if not isinstance(rec, dict):
            continue
        rid = rec.get("facet_id") or rec.get("id")
        by_id[str(rid)] = rec

    out = []
    for it in items:
        rid = str(it.get("facet_id"))
        rec = by_id.get(rid)
        if rec is None:
            out.append(ModelResult(
                facet_id=rid, status="insufficient_evidence", score=None,
                confidence=0.0, reason="Model did not return this facet."))
            continue
        status = str(rec.get("status", "scored")).lower()
        if status in ("not_observable", "insufficient_evidence",
                      "abstain", "cannot_score", "n/a"):
            out.append(ModelResult(
                facet_id=rid, status=status, score=None,
                confidence=_to_float(rec.get("confidence")),
                reason=str(rec.get("reason", "") or rec.get("evidence", "") or "")[:200]))
            continue
        # scored path
        score = _to_score(rec.get("score"))
        out.append(ModelResult(
            facet_id=rid, status="scored", score=score,
            confidence=_to_float(rec.get("confidence")),
            reason=str(rec.get("reason", "") or rec.get("evidence", "") or "")[:200]))
    return out


def _to_score(v):
    try:
        s = int(float(v))
    except (TypeError, ValueError):
        return None
    return max(1, min(5, s))


def _to_float(v):
    try:
        return max(0.0, min(1.0, float(v)))
    except (TypeError, ValueError):
        return 0.0


def _all_insufficient(items, reason) -> list[ModelResult]:
    return [ModelResult(facet_id=it["facet_id"], status="insufficient_evidence",
                        score=None, confidence=0.0, reason=reason)
            for it in items]
