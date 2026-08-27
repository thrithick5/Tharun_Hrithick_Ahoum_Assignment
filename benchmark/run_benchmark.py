"""Part 3 - Compact benchmark + failure analysis.

Runs the pipeline over the crafted conversations (deterministic MockModel by
default so the whole battery is reproducible offline; pass --llm to use an
OpenAI-compatible LLM backend) and compares against the partial human
reference set.

Three axes are evaluated:
  1. Correctness of the pipeline's structural abstention: every non-observable
     facet's expected output must be 'not_observable' (never invented).
  2. Scoring agreement on the observable facets we authored reference labels for
     (acceptance if the reference says 'abstain' and the system abstained, or
     if a numeric reference score matches the system score).
  3. Retrieval recall: whether each referenced facet was retrieved at all,
     since a facet never surfaced can never be correctly scored.

Outputs:
  benchmark/outputs/results_<backend>.json - full structured scores
  benchmark/outputs/report_<backend>.txt   - findings + failure modes
"""

from __future__ import annotations

import argparse
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, _ROOT)

from scoring import ScoringPipeline
from models import MockModel, OpenAICompatModel
from benchmark.conversations import CONVERSATIONS
from benchmark.facets_sample import FACETS
from benchmark.reference import REFERENCE, ALL_NON_OBSERVABLE, normalize_reference_value

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def run_all(pipeline: ScoringPipeline, topk=20) -> dict:
    results = {}
    for convo in CONVERSATIONS:
        text = convo["text"]
        scores = pipeline.score_conversation(text, topk=topk)
        results[convo["id"]] = {
            "category": convo["category"],
            "trap": convo.get("trap"),
            "results": scores,
        }
    return results


def evaluate(results: dict) -> dict:
    """Return per-axis metrics + a JSON-serializable analysis."""
    stats = {
        "total_retrieved": 0,
        "retrieval_hits": 0,       # target facets surfaced at all
        "target_nonobs": 0,        # target non-observable outcome checks
        "nonobs_correct_abstain": 0,
        "target_obs": 0,           # observable reference expectations met
        "obs_met": 0,
        "abstain_expected": 0,
        "abstain_got": 0,
        "missing_facets": [],      # target facets never retrieved
    }
    notes = []
    failure_categories = {
        "false_positive_too_sure": 0,   # lexical proxy over-scored weak/ambiguous evidence
        "semantic_trap_not_detected": 0,  # sarcasm/contradiction/quote mis-scored by lexical proxy
        "calibration_off_by_1": 0,      # right direction, not exact ordinal
    }

    # build id->name map
    name_by_id = {f["id"]: f["name"] for f in FACETS}
    # non-oberservable ids expected to be flagged
    nonobs_ids = {f["id"] for f in FACETS if f["expected_category"] == "non_observable"}

    for cid, bundle in results.items():
        scores = bundle["results"]
        convo_cat = bundle["category"]
        stats["total_retrieved"] += len(scores)
        # facet_id -> status/score for easy lookup
        got = {}
        for s in scores:
            got[str(s["facet_id"])] = s

        ref = REFERENCE.get(cid, {})

        # 3. retrieval recall: every *referenced observable* facet should surface
        for fid in ref.keys():
            if str(fid) not in got:
                stats["missing_facets"].append((cid, fid, name_by_id.get(fid)))

        # 1. non-observable structural abstention
        for fid in nonobs_ids:
            name = name_by_id.get(fid, "")
            # only check if this facet was retrieved (in scope for this snippet)
            if fw := got.get(str(fid), None):
                stats["target_nonobs"] += 1
                if fw["status"] == "not_observable":
                    stats["nonobs_correct_abstain"] += 1
                else:
                    notes.append(
                        f"[{cid}] non-observable {fid} ({name}) NOT abstained: "
                        f"status={fw['status']} score={fw['score']}")

        # 2. observable reference agreement
        for fid, exp in ref.items():
            exp = normalize_reference_value(exp)
            fw = got.get(str(fid))
            if fw is None:
                continue  # not retrieved -> handled in missing
            if exp == "abstain":
                stats["abstain_expected"] += 1
                if fw["status"] in ("insufficient_evidence", "not_observable"):
                    stats["abstain_got"] += 1
                    stats["obs_met"] += 1
                else:
                    stats["target_obs"] += 1  # count as a miss below
                    if convo_cat in ("ambiguous", "contradictory", "sarcastic", "quoted"):
                        failure_categories["semantic_trap_not_detected"] += 1
                    else:
                        failure_categories["false_positive_too_sure"] += 1
                    notes.append(
                        f"[{cid}] expected abstain for {fid} ({name_by_id.get(fid)}), "
                        f"but got score={fw['score']} (status={fw['status']})")
            else:
                stats["target_obs"] += 1
                if fw["status"] == "scored" and fw["score"] == exp:
                    stats["obs_met"] += 1
                else:
                    # categorize the miss
                    cat = convo_cat
                    if cat in ("ambiguous", "contradictory", "sarcastic", "quoted"):
                        failure_categories["semantic_trap_not_detected"] += 1
                    elif fw["status"] == "scored" and isinstance(exp, int) and \
                            abs(fw["score"] - exp) == 1:
                        failure_categories["calibration_off_by_1"] += 1
                    else:
                        failure_categories["false_positive_too_sure"] += 1
                    notes.append(
                        f"[{cid}] observed facet {fid} ({name_by_id.get(fid)}): "
                        f"expected score {exp}, got status={fw['status']} score={fw['score']}")
    stats["failure_categories"] = failure_categories

    # retrieval recall of target facets
    target_all = set()
    for cid, bundle in results.items():
        ref = REFERENCE.get(cid, {})
        for fid in list(ref.keys()):
            target_all.add((cid, fid))
    retrieved_union = set()
    for cid, bundle in results.items():
        got_ids = {s["facet_id"] for s in bundle["results"]}
        for fid in REFERENCE.get(cid, {}):
            if str(fid) in got_ids:
                retrieved_union.add((cid, fid))
    stats["target_retrievable"] = len(target_all)
    stats["target_retrieved"] = len(retrieved_union)

    stats["obs_recall"] = (retrieved_union & target_all) and \
        len(retrieved_union & target_all) / len(target_all) if target_all else 0.0
    stats["obs_agreement"] = stats["obs_met"] / stats["target_obs"] if stats["target_obs"] else 0.0
    stats["nonobs_abstention_rate"] = stats["nonobs_correct_abstain"] / \
        stats["target_nonobs"] if stats["target_nonobs"] else 0.0
    stats["notes"] = notes
    return stats


def render_report(stats: dict) -> str:
    L = []
    L.append("BENCHMARK REPORT")
    L.append("=" * 60)
    L.append(f"Total facets retrieved across conversations : {stats['total_retrieved']}")
    L.append(f"Target (referenced) observable facets        : {stats['target_retrievable']}")
    L.append(f"  retrieved at least once                    : {stats['target_retrieved']}")
    L.append(f"  retrieval recall of referenced facets      : {stats['obs_recall']:.2f}")
    L.append(f"Non-observable outcome checks                : {stats['target_nonobs']}")
    L.append(f"  correctly abstained (not_observable)       : {stats['nonobs_correct_abstain']} "
             f"({stats['nonobs_abstention_rate']:.2f})")
    L.append(f"Observable reference expectations checked    : {stats['target_obs']}")
    L.append(f"  met (score-match or expected-abstain)      : {stats['obs_met']} "
             f"({stats['obs_agreement']:.2f})")
    L.append("")
    L.append("FAILURE-CATEGORY ANALYSIS")
    L.append("-" * 60)
    for k, v in stats.get("failure_categories", {}).items():
        L.append(f"  {k:26s} {v}")
    L.append("")
    L.append("FAILURE MODES / NOTES")
    L.append("-" * 60)
    for n in stats.get("notes", []):
        L.append("  " + n)
    if not stats.get("notes"):
        L.append("  (no reference-rule violations logged)")
    L.append("")
    L.append("Missing target facets (never retrieved so cannot be scored):")
    for cid, fid, name in stats.get("missing_facets", []):
        L.append(f"  - {cid} facet {fid} ({name})")
    L.append("")
    L.append("NOTE: With the default deterministic MockModel, observable scoring is a")
    L.append("lexical evidence proxy. The system mock deliberately fails on quoted/")
    L.append("sarcastic/counterfactual traps (it cannot reason about semantics); the")
    L.append("LLM backend is designed to handle these via the scoring system prompt.")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--llm", action="store_true", help="use OpenAI-compatible LLM backend")
    ap.add_argument("--model", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--retrieval", default="bm25", choices=["bm25", "tfidf"])
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    if args.llm:
        model = OpenAICompatModel(base_url=args.base_url, model=args.model)
        backend = "llm"
    else:
        model = MockModel()
        backend = "mock"

    pipe = ScoringPipeline(model=model, k=args.topk, retrieval=args.retrieval)
    results = run_all(pipe, topk=args.topk)
    stats = evaluate(results)

    with open(os.path.join(OUT_DIR, f"results_{backend}.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    report = render_report(stats)
    with open(os.path.join(OUT_DIR, f"report_{backend}.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
