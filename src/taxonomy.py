"""Domain knowledge for classifying facet rows in the catalogue.

The attached CSV couples a broad spectrum of facets: personality traits
observable from self-reported conversation, psychometric constructs, and an
exotic tail of medical/biochemical, biographical, and spiritual-exotic
metrics (some near-malformed). We encode a deterministic keyword-led
taxonomy so preprocessing is reproducible and auditable (no hand-labeling
of all 399 rows, only a few curated exception overrides).

The taxonomy drives three downstream fields:
  * facet_type               - broad domain bucket
  * conversation_observable  - can a short conversation reasonably evidence it?
  * sensitivity              - privacy / harm tier
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Facet types
# ---------------------------------------------------------------------------
PSYCHOMETRIC = "psychometric"        # validated scales / subcomponents / constructs
PERSONALITY = "personality"          # traits + facets / sub-facets
BEHAVIORAL = "behavioral"            # observable everyday behavior / habits / skills
COGNITIVE = "cognitive_ability"      # ability/reasoning/literacy measures
SPIRITUAL = "spiritual_religious"    # religious / spiritual / esoteric metrics
MEDICAL = "medical_biological"       # lab values, diagnoses, biomarkers
BIOGRAPHICAL = "biographical"        # life events, demographics, history
CULTURAL = "cultural_lifestyle"      # preferences, culture, lifestyle
SOCIAL = "social_relationship"       # relationships / communication / leadership
MALFORMED = "malformed"              # header-like or unparseable shell rows
UNCLASSIFIED = "unclassified"

# ---------------------------------------------------------------------------
# Facet type string identifiers (NOT the keyword lists above)
# ---------------------------------------------------------------------------
MEDICAL_TYPE = "medical_biological"
SPIRITUAL_TYPE = "spiritual_religious"
BIOGRAPHICAL_TYPE = "biographical"
PSYCHOMETRIC_TYPE = "psychometric"
COGNITIVE_TYPE = "cognitive_ability"
BEHAVIORAL_TYPE = "behavioral"
SOCIAL_TYPE = "social_relationship"
CULTURAL_TYPE = "cultural_lifestyle"
PERSONALITY_TYPE = "personality"
UNCLASSIFIED_TYPE = "unclassified"

# ---------------------------------------------------------------------------
# Header / container / separator rows -> should never be scored
# ---------------------------------------------------------------------------

# These are section headers from some upstream catalog ("Leadership Styles:",
# "Big Five facet Openness", "...Subcomponents:"), not individual facets.
HEADER_RE = re.compile(
    r"(^|:\s*$)\s*(component|component|subcomponent|facet|scale|domain|style|"
    r"inventory|subcomponents|leadership|parameter|measure|index|score)\s*:?\s*$",
    re.IGNORECASE,
)
CONTAINER_SUFFIXES = [
    "subcomponents:",
    "components:",
    "leadership styles:",
    "styles and behaviors:",
    "facets:",
    "parameters and their end points:",
    "themes:",
    "subcomponents",
    "motivational drivers:",
    "work styles",
    "end points:",
    "components:",
]

# ---------------------------------------------------------------------------
# Keyword buckets
# ---------------------------------------------------------------------------
MEDICAL = [
    "level", "count", "score", "index", "metric", "scale", "diagnosis",
    "serotonin", "parathyroid", "basophil", "chromatin", "immune-response age",
    "metabolic rate", "polygenic risk", "sleep-disorder", "sleep apnea",
    "chronic pain", "caffeine sensitivity gene", "caffeine intake",
    "drug-use history", "physical-violence exposure", "vision-check",
]

SPIRITUAL = [
    "sufi", "quran", "kabbalah", "zohar", "bhagavad", "vratic", "vows",
    "i ching", "hexagram", "baha", "ridvan", "reiki", "astrology", "rising sign",
    "meditation", "mantra", "chanting", "dhikr", "kirtan", "gnostic", "archon",
    "sukkot", "lulav", "shabbat", "yoga", "pilgrimage", "hajj", "umrah",
    "scripture", "surah", "seerah", "sacred text", "spiritual", "holiness",
    "holiness", "spiritual pain", "spirituality", "sufi retreat", "channeling",
    "shadow work", "promised messiah", "sikh", "jewish", "hindu", "islamic",
    "buddhist", "new-age", "energy-healing", "aura", "eightfold", "buddha",
    "sahasrara", "chakra", "resonance level",
]

BIOGRAPHICAL = [
    "nationality", "passport-stamps", "digital-nomad", "drug-use history",
    "physical-violence exposure", "childhood experiences", "travel-companions",
    "commute time", "subscription count", "blog-subscriber",
    "peer-to-peer lending", "home-security-system",
]

PSYCHOMETRIC = [
    "scale", "score", "index", "composite", "inventory", "component",
    "measure", "subcomponent", "trait score", "construct", "metric",
    "attachment avoidance", "attachment style", "self-esteem", "self-efficacy",
    "neuroticism", "psychoticism", "hysteria", "hypomania", "iq",
    "intelligence quotient", "hopelessness", "depression", "dep (",
    "subscale", "expectancies", "attribution",
]

COGNITIVE = [
    "reasoning", "i.q", "iq", "intelligence", "arithmetic", "math",
    "numerical", "spatial", "memory", "recall", "auditory", "analogies",
    "sequence", "synthesis", "understanding", "learning style", "estimating",
    "filing skills", "alphabetical", "spelling", "comprehension", "attention",
    "divided attention", "working memory", "processing", "epistemology",
    "language use", "sentence structure", "facts", "estimation",
    "mental arithmetic", "logical", "materials", "mechanical concepts",
]

BEHAVIORAL = [
    "frequency", "hours", "count", "sessions", "number", "usage", "habit",
    "dietary", "snacking", "breakfast", "processed-food", "sleep-environment",
    "wake-time", "museums", "choir", "dance", "music-lessons", "cooking",
    "volunteer", "community", "eco-tourism", "sustainable-transport",
    "public-transport", "peer-collaboration", "meeting deadlines", "safety",
    "cloud-backup", "open-source", "gamified", "craft", "reading",
]

SOCIAL = [
    "leadership", "relationship", "communication", "collaboration",
    "cooperation", "listening", "eye-contact", "delegation", "assertiveness",
    "dominance", "affiliation", "affection", "attachment", "negotiating",
    "influence", "social", "ethics", "ethical", "civility", "sportsmanship",
    "fairness", "opportunism",
]

CULTURAL = [
    "culture", "multiculturalism", "nationality", "preference", "style",
    "consumption", "habits", "outdoor", "commute", "nightlife", "arts",
    "humanities", "culinary",
]

PERSONALITY = [
    "trait", "personality", "openness", "conscientiousness", "agreeableness",
    "extraversion", "neuroticism", "honesty-humility", "hexaco", "facets:",
    "warm", "trust", "mercy", "modesty", "fairness",
]

# Conversational evidence cannot directly supply these; still surfaced so the
# system can *abstain* on them explicitly rather than silently drop them.
ABSTAIN_MEDICAL = [
    "fsl", "fsh level", "parathyroid", "serotonin", "basophil",
    "chromatin-accessibility", "immune-response age", "metabolic rate",
    "polygenic risk", "diagnosis", "caffeine sensitivity gene", "blood",
    "glucose", "cortisol",
]

# Curated overrides where an exotic string is NOT really a facet at all, just
# a malformed/header-looking row (verified manually once, not hand-labeled
# wholesale).
MALFORMED_OVERRIDES = {
    "facets": "header",
    "additional common parameters and their end points:": "header",
    "time orientation end points:": "header",
    "relationship building themes:": "header",
    "innovation and creativity components:": "header",
    "affiliation motivation:": "header",
    "listening skills subcomponents:": "header",
    "psychomotor ability subcomponents:": "header",
    "adaptability and flexibility subcomponents:": "header",
    "adaptability and flexibility:": "header",
    "behavioral tendencies and subcomponents:": "header",
    "numerical reasoning subcomponents:": "header",
    "numerical reasoning:": "header",
    "conscientiousness facets:": "header",
    "leadership styles:": "header",
    "leadership styles and behaviors:": "header",
    "leadership potential:": "header",
    "transactional leadership:": "header",
    "democratic leadership:": "header",
    "motivational drivers:": "header",
    "work styles": "header",
    "computer skills:": "header",
    "innovation and creativity components": "header",
}


@dataclass
class Facet:
    raw: str

    @property
    def lower(self) -> str:
        return self.raw.strip().lower()

    @property
    def cleaned(self) -> str:
        """Strip leading catalogue item numbers (e.g. '800. Sufi ...')."""
        return re.sub(r"^\s*\d+[\.\)\-]?\s*", "", self.raw).strip()

    @property
    def normalized(self) -> str:
        """Lowercase, collapse whitespace, drop stray punctuation."""
        s = self.cleaned.lower()
        s = re.sub(r"\s+", " ", s)
        s = re.sub(r"[^a-z0-9 /\-–—:'().]", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s


def _has_any(text: str, words) -> bool:
    return any(w in text for w in words)


def is_container(row: str) -> bool:
    s = row.strip().lower()
    if not s:
        return True
    if s in MALFORMED_OVERRIDES:
        return True
    if HEADER_RE.search(s):
        return True
    if any(s.endswith(suf) for suf in CONTAINER_SUFFIXES):
        return True
    if s in ("facets", "facets:"):
        return True
    return False


def classify(row: str) -> dict:
    """Return facet_type / conversation_observable / sensitivity for a row."""
    f = Facet(row)
    norm = f.normalized
    low = f.lower

    if not low:
        return dict(facet_type=MALFORMED, conversation_observable=False,
                    sensitivity="low", abstention_reason="empty row",
                    is_malformed=True, is_container=True)

    if is_container(low):
        return dict(facet_type=MALFORMED, conversation_observable=False,
                    sensitivity="low", abstention_reason="container/header row",
                    is_malformed=True, is_container=True)

    # ---- sensitivity first (privacy tier) ----
    if _has_any(norm, ABSTAIN_MEDICAL) or _has_any(norm, MEDICAL) or _has_any(norm, BIOGRAPHICAL):
        sensitivity = "high"
    elif _has_any(norm, SPIRITUAL):
        sensitivity = "medium"
    elif _has_any(norm, CULTURAL) or _has_any(norm, BEHAVIORAL):
        sensitivity = "low"
    else:
        sensitivity = "low"

    # ---- facet_type (string type names; the *_list constants carry keywords) ----
    if _has_any(norm, MEDICAL):
        facet_type = MEDICAL_TYPE
    elif _has_any(norm, SPIRITUAL):
        facet_type = SPIRITUAL_TYPE
    elif _has_any(norm, BIOGRAPHICAL):
        facet_type = BIOGRAPHICAL_TYPE
    elif _has_any(norm, COGNITIVE):
        facet_type = COGNITIVE_TYPE
    elif _has_any(norm, PSYCHOMETRIC):
        facet_type = PSYCHOMETRIC_TYPE
    elif _has_any(norm, PERSONALITY):
        facet_type = PERSONALITY_TYPE
    elif _has_any(norm, SOCIAL):
        facet_type = SOCIAL_TYPE
    elif _has_any(norm, BEHAVIORAL):
        facet_type = BEHAVIORAL_TYPE
    elif _has_any(norm, CULTURAL):
        facet_type = CULTURAL_TYPE
    else:
        facet_type = UNCLASSIFIED_TYPE

    # ---- conversation observability ----
    # Medical/biographical/spiritual-exotic cannot be inferred from text alone.
    if facet_type in (MEDICAL_TYPE, BIOGRAPHICAL_TYPE, SPIRITUAL_TYPE):
        conversation_observable = False
    elif facet_type in (PSYCHOMETRIC, COGNITIVE, PERSONALITY, BEHAVIORAL,
                        SOCIAL, CULTURAL):
        conversation_observable = True
    else:
        conversation_observable = True  # liberal default; scorer must abstain w/o evidence

    # ---- abstention_reason ----
    if not conversation_observable:
        reason = (
            "requires_external_evidence" if facet_type == MEDICAL_TYPE
            else "requires_biographical_evidence" if facet_type == BIOGRAPHICAL_TYPE
            else "requires_external_or_spiritual_evidence" if facet_type == SPIRITUAL_TYPE
            else "no_supporting_evidence"
        )
    else:
        reason = None

    return dict(
        facet_type=facet_type,
        conversation_observable=bool(conversation_observable),
        sensitivity=sensitivity,
        abstention_reason=reason,
        is_malformed=bool(facet_type == MEDICAL_TYPE and _has_any(norm, ["diagnosis"]) and not _has_any(norm, ["scale", "score", "index"])),
        is_container=False,
    )
