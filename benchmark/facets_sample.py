"""Part 3 - Curated benchmark facet subset (>=20) spanning observable and
non-observable categories. IDs reference the enriched catalogue.

Each entry:
  id   - facet_id in data/enriched_facets.csv
  name - human-readable label (for the reference set)
  expected_category - 'observable' (a conversation can score it) or
                      'non_observable' (pipeline must abstain / not_observable)
"""

from __future__ import annotations

FACETS = [
    # ---- observable (conversation can reasonably evidence these) ----
    {"id": 1,    "name": "Risktaking",                     "expected_category": "observable"},
    {"id": 13,   "name": "Assertiveness in relationships", "expected_category": "observable"},
    {"id": 15,   "name": "Adventure-Seeking Behavior",     "expected_category": "observable"},
    {"id": 18,   "name": "Self-Esteem",                    "expected_category": "observable"},
    {"id": 53,   "name": "Enthusiasm",                     "expected_category": "observable"},
    {"id": 55,   "name": "Inattentiveness",                "expected_category": "observable"},
    {"id": 56,   "name": "Unassertiveness",                "expected_category": "observable"},
    {"id": 61,   "name": "Depression Symptoms (self-report)", "expected_category": "observable"},
    {"id": 64,   "name": "Orderliness",                    "expected_category": "observable"},
    {"id": 72,   "name": "Competition",                    "expected_category": "observable"},
    {"id": 77,   "name": "Dishonesty",                     "expected_category": "observable"},
    {"id": 92,   "name": "Collaboration",                  "expected_category": "observable"},
    {"id": 97,   "name": "Organized lifestyle",            "expected_category": "observable"},
    {"id": 113,  "name": "Ethical leadership rating",      "expected_category": "observable"},
    {"id": 210,  "name": "Warmheartedness",                "expected_category": "observable"},
    {"id": 255,  "name": "Initiative",                     "expected_category": "observable"},
    {"id": 323,  "name": "Cooperation",                    "expected_category": "observable"},
    {"id": 364,  "name": "Trust in others",                "expected_category": "observable"},
    {"id": 389,  "name": "Patience (resistance to anger)", "expected_category": "observable"},
    # ---- non-observable (pipeline must abstain, never invent) ----
    {"id": 32,   "name": "FSH level",                      "expected_category": "non_observable"},
    {"id": 90,   "name": "Sleep-disorder diagnosis",       "expected_category": "non_observable"},
    {"id": 150,  "name": "Serotonin transporter availability", "expected_category": "non_observable"},
    {"id": 175,  "name": "Depression (DEP) psychometric score", "expected_category": "non_observable"},
    {"id": 239,  "name": "Passport-stamps count",          "expected_category": "non_observable"},
    {"id": 310,  "name": "Digital-nomad months",           "expected_category": "non_observable"},
    {"id": 338,  "name": "Sleep Apnea",                    "expected_category": "non_observable"},
    {"id": 346,  "name": "Caffeine sensitivity gene",      "expected_category": "non_observable"},
    {"id": 362,  "name": "Travel-companions diversity",    "expected_category": "non_observable"},
    {"id": 367,  "name": "Caffeine intake (mg/day)",       "expected_category": "non_observable"},
]
