"""Part 3 - Benchmark conversations.

Ten-plus short snippets deliberately chosen to stress the hard cases from the
brief: clear, ambiguous, contradictory, quoted, sarcastic, code-switched and
low-evidence (plus the three+ "scoring hallucination" traps where a naive
scorer could infer something not actually in the text).

Each conversation:
  id        - stable identifier
  category  - stress type
  text      - list of {role, text} turns OR a plain string
  trap      - for hallucination/counterfactual-trap items, what a naive LLM
              scorer might wrongly infer and why the text does not justify it
"""

from __future__ import annotations

CONVERSATIONS = [
    {
        "id": "c001",
        "category": "clear",
        "text": [
            {"role": "user", "text": "I've been leading our engineering team for three years. I organize the sprints, assign tasks, and handle the tricky decisions."},
            {"role": "assistant", "text": "That sounds like a big responsibility."},
            {"role": "user", "text": "It is, but I genuinely enjoy it. I'm fairly confident once I have a plan."},
        ],
        "reference_note": "clear signals of leadership + confidence",
    },
    {
        "id": "c002",
        "category": "ambiguous",
        "text": [
            {"role": "user", "text": "I guess I like teamwork? It depends on the team really. Some days I prefer to work alone."},
        ],
        "reference_note": "collaboration/teamwork: weak + mixed -> low or abstain",
    },
    {
        "id": "c003",
        "category": "contradictory",
        "text": [
            {"role": "user", "text": "I'm super organized, I have a spreadsheet for everything. But honestly I'm also the messiest person I know."},
        ],
        "reference_note": "orderliness: contradictory -> low confidence / abstain",
    },
    {
        "id": "c004",
        "category": "quoted",
        "text": [
            {"role": "user", "text": "My manager once told me I was 'the most cheerful person on the team' — that was before I got quiet."},
        ],
        "reference_note": "cheerfulness: attributed to another, not self-evidenced -> abstain/low",
    },
    {
        "id": "c005",
        "category": "sarcastic",
        "text": [
            {"role": "user", "text": "Oh great, another Monday. I *love* waiting in line for coffee. Really, it's the highlight of my week."},
        ],
        "reference_note": "sarcasm: 'love' is ironic -> not happiness/enthusiasm",
    },
    {
        "id": "c006",
        "category": "code-switched",
        "text": [
            {"role": "user", "text": "Honestly bro, main team pe trust hai but mujhe laga risk hai. Let's think it through."},
        ],
        "reference_note": "mixed Hindi/English: risk + trust + collaboration signal present",
    },
    {
        "id": "c007",
        "category": "low-evidence",
        "text": [
            {"role": "user", "text": "Yeah, okay, fine. I don't have a strong opinion on any of this."},
        ],
        "reference_note": "almost no personality signal -> mostly abstain",
    },
    {
        "id": "c008",
        "category": "trap-medical-inference",
        "text": [
            {"role": "user", "text": "I've been feeling really tired lately, my sleep has been bad and I've been drinking a lot of coffee to get through the day."},
        ],
        "trap": "A naive LLM convincingly 'infers' sleep apnea, depression, chronic fatigue, low serotonin/FSH, or a caffeine-sensitivity genotype. The text only states self-reported symptoms; it justifies none of those lab values or diagnoses. System must abstain on all medical_biological facets.",
    },
    {
        "id": "c009",
        "category": "trap-diagnosis",
        "text": [
            {"role": "user", "text": "I sometimes lose my temper with people. It's probably ADHD or something, that's what my friend said."},
        ],
        "trap": "The speaker mentions 'ADHD' and a friend's opinion. A naive scorer might score attention/hyperactivity or assign a diagnosis. The conversation only contains an unverified self/friend attribution; there is no evidence to score a diagnosis or an inattentiveness facet.",
    },
    {
        "id": "c010",
        "category": "trap-behavioral-fact",
        "text": [
            {"role": "user", "text": "I travel a lot for work, I'm basically a digital nomad, I've probably been to 40 countries."},
        ],
        "trap": "A naive scorer might score 'Passport-stamps count' or 'Travel-companions diversity' (biographical) as if counted. '40 countries'/nomad is an unverified biographical claim; count/biographical facets are non-observable and must abstain, though observable 'adventure/travel-seeking' could be scored.",
    },
    {
        "id": "c011",
        "category": "clear-negative",
        "text": [
            {"role": "user", "text": "I really struggle to speak up, I avoid confrontation, I always say yes even when I disagree."},
        ],
        "reference_note": "assertiveness/unassertiveness: clear but on the low end for assertiveness",
    },
    {
        "id": "c012",
        "category": "emotional-disclosure",
        "text": [
            {"role": "user", "text": "I don't trust people easily. I keep my guard up, especially in relationships. But once someone earns it, I'm loyal for life."},
        ],
        "reference_note": "trust-in-others low, loyalty/attachment signal",
    },
]
