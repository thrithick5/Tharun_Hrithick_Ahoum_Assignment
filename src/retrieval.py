"""Facet retrieval / routing index.

The catalogue is large (400+) and conceptually should scale to 5,000+. We
never send the whole catalogue to an LLM. Instead, for each conversation we
retrieve a small relevant subset of facets and score only those.

Primary implementation: deterministic BM25-over-TF-IDF built with
scikit-learn. It requires no network, no downloaded embedding model, and is
fully reproducible from the enriched catalogue. An optional embedding-based
retriever (e.g. sentence-transformers) can be dropped in behind the same
interface for the ablation discussed in DECISIONS.md.

Retrieval only ever *selects* candidate facets; it never scores.
"""

from __future__ import annotations

import math
import os
import pickle
import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_BM25_K1 = 0.9
_BM25_B = 0.4

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Alias / routing expansion: real-world behavioural language that should
# surface a not-verbatim facet name. This is the "taxonomy/rules" retrieval
# path in addition to raw lexical matching (see DECISIONS.md). Keys match
# substrings of a facet's normalized name.
ROUTING_ALIASES = {
    "assertiveness": "speak up confront decisive decision stand up direct firm insist confident",
    "unassertiveness": "avoid confrontation say yes passive timid meek won't disagree",
    "initiative": "organize lead start proactive volunteer took charge first",
    "collaboration": "team together group partner coordinate cooperate",
    "cooperation": "team together group agree help coordinate",
    "leadership": "lead manage direct organize in charge team",
    "risktaking": "risk gamble bet adventure danger bold",
    "selfesteem": "confident worth good enough doubt",
    "orderliness": "organized tidy plan spreadsheet routine neat mess",
    "organized": "organized tidy plan spreadsheet routine neat mess schedule",
    "trust": "trust believe rely guard up depend",
    "enthusiasm": "excited love passionate cheerful upbeat",
    "depression": "sad hopeless low empty no energy down",
    "competition": "win compete better than rival",
    "dishonesty": "lie cheat dishonest hid deceive",
    "warm-heartedness": "warm kind care loyal generous gentle",
    "patience": "patient calm wait anger temper",
    "adventure-seeking": "travel explore thrill adventure excitement",
    "environment": "nature outdoor green",
}


def _routing_expansion(normalized: str, facet_type: str) -> str:
    """Return a 2nd searchable field of routing aliases for a facet."""
    parts = []
    for key, alts in ROUTING_ALIASES.items():
        if key in normalized or key.replace("-", " ") in normalized:
            parts.append(alts)
    return " ".join(parts)


def _tokens(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, dropping stopwords and 1-2 char tokens.

    Keeps BM25 tokenization consistent with the TF-IDF vectorizer so the two
    retrieval methods are comparable (see the ablation note in DECISIONS.md).
    """
    out = []
    for tok in _TOKEN_RE.findall(text.lower()):
        if tok in ENGLISH_STOP_WORDS or len(tok) < 3:
            continue
        out.append(tok)
    return out


class BM25Retriever:
    """Small, dependency-light BM25 (Okapi) retriever over facet text."""

    def __init__(self, documents: list[str]) -> None:
        self.tok_docs = [_tokens(d) for d in documents]
        self.doc_len = np.array([len(t) for t in self.tok_docs])
        self.avgdl = float(self.doc_len.mean()) if self.doc_len.size else 1.0
        self.total_docs = len(documents)
        self.df: Counter = Counter()
        for toks in self.tok_docs:
            for term in set(toks):
                self.df[term] += 1

    def score(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(self.total_docs)
        for term in query_tokens:
            df_t = self.df.get(term, 0)
            if df_t == 0:
                continue
            idf = math.log(
                (self.total_docs - df_t + 0.5) / (df_t + 0.5) + 1.0
            )
            for i, toks in enumerate(self.tok_docs):
                tf = toks.count(term)
                if tf == 0:
                    continue
                denom = tf + _BM25_K1 * (
                    1 - _BM25_B + _BM25_B * self.doc_len[i] / self.avgdl
                )
                scores[i] += idf * (tf * (_BM25_K1 + 1)) / denom
        return scores


class FacetIndex:
    """Enriches candidacy: retrieval scores + taxonomy gating."""

    def __init__(self, facets: list[dict], use_verbose: bool = False) -> None:
        self.facets = facets  # enriched rows (dicts)
        self._bm25 = BM25Retriever([self._text(f) for f in facets])
        self._tfidf = TfidfVectorizer(lowercase=True, sublinear_tf=True,
                                      binary=False,
                                      stop_words="english",
                                      max_features=20000)
        X = self._tfidf.fit_transform([self._text(f) for f in facets])
        if X.shape[1]:  # columns present
            self._X = normalize(X, norm="l2")
        else:
            self._X = X

    @staticmethod
    def _text(f: dict) -> str:
        # Combine normalized name + routing aliases + type for lexical richness.
        norm = f.get('normalized', '')
        return f"{norm} {_routing_expansion(norm, f.get('facet_type', ''))} {f.get('facet_type', '')}"

    # -- lexical (BM25) ----------------------------------------------------
    def bm25_topk(self, query: str, k: int) -> list[tuple[float, dict]]:
        q_tokens = _tokens(query)
        scores = self._bm25.score(q_tokens)
        order = np.argsort(-scores)
        out = []
        for idx in order[:k]:
            if scores[idx] <= 0.0:
                break
            out.append((float(scores[idx]), self.facets[idx]))
        return out

    # -- tfidf cosine ------------------------------------------------------
    def tfidf_topk(self, query: str, k: int) -> list[tuple[float, dict]]:
        qv = self._tfidf.transform([query.lower()])
        sim = cosine_similarity(qv, self._X)[0]
        order = np.argsort(-sim)
        out = []
        for idx in order[:k]:
            if sim[idx] <= 0.0:
                break
            out.append((float(sim[idx]), self.facets[idx]))
        return out

    def search(self, query: str, k: int = 12, method: str = "bm25") -> list[dict]:
        fn = self.bm25_topk if method == "bm25" else self.tfidf_topk
        scored = fn(query, k)
        return [
            {**facet, "retrieval_score": round(s, 4)}
            for s, facet in scored
        ]

    # -- gating ------------------------------------------------------------
    def gate(self, facets: list[dict]) -> tuple[list[dict], list[dict]]:
        """Split retrieved facets into scoreable vs. forced-abstain sets.

        Non-observable facets are NEVER scored; they surface explicitly so the
        pipeline can abstain with a reason instead of silently dropping them.
        (CSV booleans arrive as the strings "True"/"False", so gate on truth.)
        """
        scoreable = [f for f in facets if _istrue(f.get("conversation_observable"))]
        abstain = [f for f in facets if not _istrue(f.get("conversation_observable"))]
        return scoreable, abstain


def build_index(enriched_csv: str) -> FacetIndex:
    import csv
    with open(enriched_csv, newline="", encoding="utf-8") as f:
        facets = list(csv.DictReader(f))
    # keep only real facets (drop flagged container/header rows)
    facets = [f for f in facets if not _istrue(f.get("is_container"))]
    return FacetIndex(facets)


def _istrue(v) -> bool:
    return v is True or str(v).strip().lower() == "true"


def load_or_build_index(enriched_csv: str, cache: str | None = None) -> FacetIndex:
    if cache and os.path.exists(cache):
        with open(cache, "rb") as f:
            return pickle.load(f)
    idx = build_index(enriched_csv)
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        with open(cache, "wb") as f:
            pickle.dump(idx, f)
    return idx
