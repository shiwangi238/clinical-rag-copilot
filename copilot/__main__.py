"""Command line entry point: ``python -m copilot "your question" [--offline]``."""
from __future__ import annotations

import argparse

from .graph import build_copilot
from .llm import default_generator


def main() -> None:
    p = argparse.ArgumentParser(description="Grounded IVF clinical knowledge copilot")
    p.add_argument("question")
    p.add_argument("--offline", action="store_true", help="use the extractive baseline instead of Claude")
    p.add_argument("--trace", action="store_true", help="print the agent trace")
    args = p.parse_args()

    try:
        result = build_copilot(generator=default_generator(offline=args.offline)).invoke({"question": args.question})
    except Exception as e:  # most often: no Claude credentials configured
        if type(e).__module__.startswith("anthropic") or "authentication" in str(e).lower():
            raise SystemExit(f"Claude API call failed ({type(e).__name__}: {e}).\n"
                             "Set ANTHROPIC_API_KEY (or run `ant auth login`), or rerun with --offline.")
        raise

    print(f"\n{result['answer']}\n")
    print(f"status: {result['status']}")
    cited = {c.id: c for c in result.get("evidence", [])}
    if result["status"] != "abstained":
        print("sources:")
        for cid, c in cited.items():
            if f"[{cid}]" in result["answer"]:
                print(f"  [{cid}] {c.source} - {c.reference}")
    if args.trace:
        print("\ntrace:")
        for step in result["trace"]:
            print(f"  {step}")


if __name__ == "__main__":
    main()
