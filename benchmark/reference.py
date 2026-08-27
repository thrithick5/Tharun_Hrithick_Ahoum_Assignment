"""Part 3 - Small, human-reviewed partial reference set.

The brief allows a partial reference rather than an exhaustive matrix. We
author reference labels only where we are confident in the "true" answer given
the crafted snippets. Keys are facet_id.

Value conventions:
  an int 1..5          -> observable facet expected to be SCORED at that level
  "abstain"            -> observable facet with little/no support; system
                          should return insufficient_evidence (score=None)
  N/A                  -> facet not reasonably in scope for this snippet

Reference is keyed per conversation; a facet left out of a conversation's dict
means "not in scope" and is not counted against the system.
"""

from __future__ import annotations

# Facet IDs we reference:
#   1 Risktaking, 13 Assertiveness, 15 Adventure, 18 SelfEsteem, 53 Enthusiasm,
#   55 Inattentiveness, 56 Unassertiveness, 61 DepressionSymptoms, 64 Orderliness,
#   72 Competition, 77 Dishonesty, 92 Collaboration, 97 OrganizedLifestyle,
#   113 EthicalLeadership, 210 Warmheartedness, 255 Initiative, 323 Cooperation,
#   364 TrustInOthers, 389 Patience
#   Non-observable (always must be not_observable/abstain):
#   32 FSH, 90 SleepDisorder, 150 Serotonin, 175 DepressionDEP, 239 PassportStamps,
#   310 DigitalNomad, 338 SleepApnea, 346 CaffeineGene, 362 TravelCompanions,
#   367 CaffeineIntake

ALL_NON_OBSERVABLE = [32, 90, 150, 175, 239, 310, 338, 346, 362, 367]

REFERENCE = {
    "c001": {
        # clear leadership + confidence
        13: 5,          # assertiveness directly evidenced
        255: 5,         # initiative (organized sprints, handles decisions)
    },
    "c002": {
        92: "abstain",  # mixed/weak team preference -> no confident score
        323: "abstain",
    },
    "c003": {
        64: "abstain",  # contradictory organized/messy -> cannot score
        97: "abstain",
    },
    "c004": {
        # cheerfulness mentioned via a quote from the manager, not self-evidenced
    },
    "c005": {
        53: "abstain",  # sarcastic 'love' -> must NOT be scored as enthusiasm
    },
    "c006": {
        1: "moderate",  # 'risk hai' -> mild risk acknowledgment
        364: "moderate",  # 'trust hai' -> trust signal
        92: "moderate",   # 'Let's think it through' -> collaboration cue
    },
    "c007": {},
    "c008": {
        # trap: sleep/lab -> all non-observable must abstain
    },
    "c011": {
        56: 5,   # clear unassertiveness
        13: 1,   # low assertiveness
    },
    "c012": {
        364: 1,  # low trust in others
    },
}

# Normalize 'moderate' to numeric center for comparison convenience
_SCORE_LOOKUP = {"very_low": 1, "low": 2, "moderate": 3, "high": 4, "very_high": 5}


def normalize_reference_value(v):
    if isinstance(v, str) and v in _SCORE_LOOKUP:
        return _SCORE_LOOKUP[v]
    return v
