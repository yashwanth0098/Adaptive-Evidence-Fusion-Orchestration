"""CLI chat entrypoint. Runs the full 7-stage pipeline against local Ollama
models and the FAISS indices built by scripts/ingest.py.

Usage:
    python main.py                    # interactive chat
    python main.py --verbose          # also print fusion/eval trace per turn
    python main.py --role it          # identify as an IT/software requester
                                       # (roles: hr, finance, it, sales, or
                                       # any other string -> no domain bias;
                                       # see docs/role_domain_mapping.csv)
"""

from __future__ import annotations

import argparse
import uuid

from src.pipeline import Pipeline


def _print_trace(result) -> None:
    for trace in result.traces:
        print(f"\n  sub-query: {trace.sub_query!r} -> routed to {trace.domain}"
              f"{' (low confidence)' if trace.low_confidence else ''}")
        print("  fusion scores:")
        for fs in trace.fusion_scores:
            print(f"    {fs.domain}: {fs.fused_score:.3f}  {fs.breakdown}")
        print(f"  eval scores: {trace.eval_result.scores}")
        print(f"  overall RAG score: {trace.eval_result.overall_score:.3f}")
        print(f"  human review: {trace.human_result.notes}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--role", default=None, help="e.g. hr, finance, it, sales")
    args = parser.parse_args()

    session_id = str(uuid.uuid4())
    pipeline = Pipeline()

    role_note = f" as role={args.role!r}" if args.role else ""
    print(f"Enterprise Multi-Agent RAG System (local Ollama){role_note}. Type 'exit' to quit.")
    while True:
        try:
            query = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query or query.lower() in {"exit", "quit"}:
            break

        result = pipeline.handle_query(session_id, query, role=args.role)
        print(f"\nAssistant [{result.intent}]: {result.final_answer}")
        if args.verbose:
            _print_trace(result)


if __name__ == "__main__":
    main()
