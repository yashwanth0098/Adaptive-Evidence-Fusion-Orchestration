"""Stage 6: Human-in-the-Loop.

Review & Validation, Feedback / Correction, Approval / Override — simulated
as a CLI prompt (Reviewer Interface (UI/Portal) in the diagram is a real
web portal; a CLI stands in for it here per the simplified-scope decision).
Answers that clear the RAG Evaluation Layer's threshold and raise no safety
flags auto-approve; everything else is routed to a human. Every outcome is
written to the Feedback Store and folded into the Policy Store, closing the
architecture's red "Feedback Loop (Continuous Learning)" back into routing.
"""

from __future__ import annotations

from dataclasses import dataclass

import config
from src.evaluator import EvaluationResult
from src.stores.feedback_store import FeedbackStore
from src.stores.policy_store import PolicyStore


@dataclass
class HumanReviewResult:
    approved: bool
    final_text: str
    was_override: bool
    notes: str


def _prompt_reviewer(query: str, domain: str, answer_text: str, eval_result: EvaluationResult) -> HumanReviewResult:
    print("\n--- Human-in-the-Loop review requested ---")
    print(f"Domain: {domain}  |  Overall RAG score: {eval_result.overall_score:.2f}")
    if eval_result.flags:
        print(f"Safety flags: {eval_result.flags}")
    print(f"Query: {query}")
    print(f"Draft answer: {answer_text}")
    try:
        choice = input("[A]pprove / [E]dit / [R]eject this answer? ").strip().lower()
    except (EOFError, OSError):
        # Non-interactive environment (e.g. automated run/tests): don't block,
        # but don't silently claim a human approved it either.
        return HumanReviewResult(
            approved=True,
            final_text=answer_text,
            was_override=False,
            notes="auto-approved: no interactive reviewer available",
        )

    if choice == "e":
        edited = input("Enter corrected answer: ").strip() or answer_text
        return HumanReviewResult(approved=True, final_text=edited, was_override=True, notes="human-edited")
    if choice == "r":
        return HumanReviewResult(
            approved=False,
            final_text="This request needs follow-up from a human reviewer before an answer can be provided.",
            was_override=True,
            notes="human-rejected",
        )
    return HumanReviewResult(approved=True, final_text=answer_text, was_override=False, notes="human-approved")


def review(
    query: str,
    domain: str,
    answer_text: str,
    eval_result: EvaluationResult,
    feedback_store: FeedbackStore,
    policy_store: PolicyStore,
) -> HumanReviewResult:
    needs_review = eval_result.overall_score < config.HUMAN_REVIEW_THRESHOLD or bool(eval_result.flags)

    if needs_review:
        result = _prompt_reviewer(query, domain, answer_text, eval_result)
    else:
        result = HumanReviewResult(
            approved=True, final_text=answer_text, was_override=False, notes="auto-approved"
        )

    feedback_store.log(
        {
            "query": query,
            "domain": domain,
            "overall_score": eval_result.overall_score,
            "needed_review": needs_review,
            "approved": result.approved,
            "was_override": result.was_override,
            "notes": result.notes,
        }
    )
    was_negative = result.was_override or not result.approved
    policy_store.apply_feedback(domain, eval_result.overall_score, was_negative)

    return result
