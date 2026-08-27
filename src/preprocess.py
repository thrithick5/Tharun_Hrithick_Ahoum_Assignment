"""Part 1 - Reproducible preprocessing + audit of the facet catalogue.

Reads the raw single-column CSV, keeps the raw value verbatim, builds a
normalized form, and attaches taxonomy / observability / sensitivity /
malformed flags. No manual editing of the source file.

Outputs:
  data/enriched_facets.csv   - one row per facet with enrichment columns
  data/audit_summary.txt     - human-readable audit of what was found
  data/facets_index.pkl      - cached retrieval index (see retrieval.py)
"""

from __future__ import annotations

import csv
import os
from collections import Counter

from taxonomy import classify, Facet

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_CSV = os.path.join(ROOT, "Facets Assignment.csv")
OUT_DIR = os.path.join(ROOT, "data")
OUT_CSV = os.path.join(OUT_DIR, "enriched_facets.csv")
OUT_SUMMARY = os.path.join(OUT_DIR, "audit_summary.txt")

OUTPUT_COLUMNS = [
    "facet_id",
    "raw_facet",
    "normalized",
    "facet_type",
    "conversation_observable",
    "sensitivity",
    "is_malformed",
    "is_container",
    "abstention_reason",
    "scoring_anchor_low",
    "scoring_anchor_high",
]


def anchor_text(facet_type: str, observable: bool) -> tuple[str, str]:
    """Return low/high scoring anchors for a facet type (ordinal 1..5)."""
    anchors = {
        "personality": (
            "Rarely/never indicated by anything the person says",
            "Consistently and strongly indicated in how they speak/behave",
        ),
        "psychometric": (
            "Little-to-no self-report aligns with the construct",
            "Self-report strongly and consistently aligns with the construct",
        ),
        "behavioral": (
            "No or negligible evidence of the behavior in this conversation",
            "Frequent, explicit evidence of the behavior in this conversation",
        ),
        "cognitive_ability": (
            "No demonstration of this ability in the given text",
            "Clear, repeated demonstration of this ability in the text",
        ),
        "social": (
            "No evidence of this social trait in the conversation",
            "Consistent explicit/behavioral evidence of this social trait",
        ),
        "cultural": (
            "No evidence of this cultural/lifestyle trait in the text",
            "Explicit, consistent evidence of this cultural/lifestyle trait",
        ),
        "medical_biological": (
            "cannot-be-scored",
            "cannot-be-scored",
        ),
        "spiritual_religious": (
            "cannot-be-scored",
            "cannot-be-scored",
        ),
        "biographical": (
            "cannot-be-scored",
            "cannot-be-scored",
        ),
        "malformed": ("n-a", "n-a"),
        "unclassified": (
            "little evidence in the text",
            "strong, repeated evidence in the text",
        ),
    }
    a = anchors.get(facet_type, anchors["unclassified"])
    return a


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    with open(SRC_CSV, newline="", encoding="utf-8") as f:
        rows = [r[0] for r in csv.reader(f)]

    header = rows[0].strip()
    entries = rows[1:]

    print(f"Source header: {header!r}")
    print(f"Total data rows: {len(entries)}")

    type_counter = Counter()
    obs_counter = Counter()
    sens_counter = Counter()
    malformed_rows = []
    container_rows = []
    empty_rows = 0

    records = []
    for i, raw in enumerate(entries, start=1):
        meta = classify(raw)
        low_anchor, high_anchor = anchor_text(meta["facet_type"], meta["conversation_observable"])

        if meta["facet_type"] == "malformed" or meta["is_malformed"]:
            malformed_rows.append(raw)
        if meta["is_container"]:
            container_rows.append(raw)
        if not raw or not raw.strip():
            empty_rows += 1

        type_counter[meta["facet_type"]] += 1
        obs_counter[meta["conversation_observable"]] += 1
        sens_counter[meta["sensitivity"]] += 1

        records.append({
            "facet_id": i,
            "raw_facet": raw,
            "normalized": Facet(raw).normalized,
            **meta,
            "scoring_anchor_low": low_anchor,
            "scoring_anchor_high": high_anchor,
        })
        # normalize dict: keep anchor fields present
        records[-1]["scoring_anchor_low"] = low_anchor
        records[-1]["scoring_anchor_high"] = high_anchor
        records[-1].pop("low_anchor", None)
        records[-1].pop("high_anchor", None)

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        w.writeheader()
        for r in records:
            w.writerow({k: r.get(k, "") for k in OUTPUT_COLUMNS})

    # ---- audit summary ----
    lines = []
    lines.append("FACET CATALOGUE AUDIT SUMMARY")
    lines.append("=" * 50)
    lines.append(f"Source rows (excl header): {len(entries)}")
    lines.append(f"Empty rows: {empty_rows}")
    lines.append(f"Container/header rows flagged: {len(container_rows)}")
    lines.append("")
    lines.append("Facet type distribution:")
    for t, c in type_counter.most_common():
        lines.append(f"  {t:22s} {c}")
    lines.append("")
    lines.append("Conversation-observable:")
    for o, c in obs_counter.most_common():
        lines.append(f"  {o!s:6s} {c}")
    lines.append("")
    lines.append("Sensitivity distribution:")
    for s, c in sens_counter.most_common():
        lines.append(f"  {s:8s} {c}")
    lines.append("")
    lines.append("Container/header-like rows flagged (not scored):")
    for r in container_rows:
        lines.append(f"  - {r!r}")
    lines.append("")
    lines.append("Observed problems this pipeline handles:")
    lines.append("  1. Header/container rows masquerading as facets -> is_container=True")
    lines.append("  2. Leading catalogue numbers ('800. Sufi practice ...') -> stripped in normalized")
    lines.append("  3. Mixed-case / non-ASCII punctuation ('Bahá’í', en-dash) -> normalized")
    lines.append("  4. Exotic non-observable metrics (lab, spiritual, biographical) -> kept but")
    lines.append("     flagged conversation_observable=False so the scorer abstains, never invents.")
    lines.append("  5. Section trailers like 'Subcomponents:' -> container detection.")

    with open(OUT_SUMMARY, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Wrote {OUT_CSV} ({len(records)} records)")
    print(f"Wrote {OUT_SUMMARY}")
    print(f"Observable: {obs_counter[True]}, non-observable: {obs_counter[False]}")


if __name__ == "__main__":
    main()
