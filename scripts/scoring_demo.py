"""Run the scoring pipeline on a conversation from the CLI.

Usage:
  python scripts/scoring_demo.py "conversation text..."
  python scripts/scoring_demo.py --file path/to/convo.txt
  python scripts/scoring_demo.py --topk 15 --retrieval tfidf --mock
  python scripts/scoring_demo.py "..." --model qwen2.5:7b-instruct --base-url http://localhost:11434/v1
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from scoring import ScoringPipeline
from models import OpenAICompatModel, MockModel


def main() -> None:
    ap = argparse.ArgumentParser(description="Score a conversation against the facet catalogue")
    ap.add_argument("text", nargs="?", help="Conversation text")
    ap.add_argument("--file", help="Read conversation from a text file")
    ap.add_argument("--topk", type=int, default=12)
    ap.add_argument("--retrieval", choices=["bm25", "tfidf"], default="bm25")
    ap.add_argument("--mock", action="store_true", help="Use deterministic mock backend")
    ap.add_argument("--model", default=None, help="OpenAI-compatible model name")
    ap.add_argument("--base-url", default=None, help="OpenAI-compatible base url")
    ap.add_argument("--out", default=None, help="Write JSON results to this file")
    args = ap.parse_args()

    if args.text:
        conversation = args.text
    elif args.file:
        with open(args.file, encoding="utf-8") as f:
            conversation = f.read()
    else:
        ap.error("provide --text or --file")

    if args.mock or not (args.model or args.base_url) and os.environ.get("SCORER_MODEL") is None:
        model = MockModel()
    else:
        model = OpenAICompatModel(base_url=args.base_url, model=args.model)

    pipe = ScoringPipeline(model=model, k=args.topk, retrieval=args.retrieval)
    results = pipe.score_conversation(conversation)

    print(json.dumps(results, indent=2, ensure_ascii=False))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
