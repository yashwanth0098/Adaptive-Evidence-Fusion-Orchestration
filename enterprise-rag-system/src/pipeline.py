"""Orchestrates the full 7-stage pipeline end to end:

User -> (1) Context Manager -> (2) Planner -> (3) Fusion Engine ->
(4) Adaptive Routing -> domain agent -> (5) RAG Evaluation -> (6) Human-in-
the-Loop -> (7) Output, with the turn recorded back into stage 1 to close
the loop for the next query in the session.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src import agents, planner
from src.context_manager import ConversationContextManager
from src.evaluator import EvaluationResult, evaluate
from src.fusion_engine import FusionScore, fuse
from src.planner import SubQuery
from src.retrieval import retrieve_all_domains
from src.role_mapping import load_role_domain_map
from src.router import RouteDecision, route
from src.stores.evaluation_store import EvaluationStore
from src.stores.feedback_store import FeedbackStore
from src.stores.policy_store import PolicyStore
from src.human_loop import HumanReviewResult, review


@dataclass
class SubQueryTrace:
    sub_query: str
    domain: str
    low_confidence: bool
    fusion_scores: list[FusionScore]
    eval_result: EvaluationResult
    human_result: HumanReviewResult


@dataclass
class PipelineResult:
    final_answer: str
    intent: str
    traces: list[SubQueryTrace] = field(default_factory=list)


def apply_role_disambiguation(query: str, plan_result: planner.PlanResult, role: str | None) -> planner.PlanResult:
    """If the planner couldn't tell which single domain a query belongs to
    (intent == "multi_domain") but the requester's role maps to exactly one
    domain, trust that over fanning out to every plausible domain — e.g.
    "what is the risk management process?" from an IT-role requester should
    answer only from IT, not HR+Finance+IT. A role with no mapping (e.g.
    "sales", which isn't covered by any of the three corpora) leaves the
    plan untouched, falling through to the existing fan-out behavior rather
    than guessing."""
    if plan_result.intent != "multi_domain" or not role:
        return plan_result

    mapped_domain = load_role_domain_map().get(role.lower())
    if not mapped_domain:
        return plan_result

    return planner.PlanResult(
        intent=mapped_domain,
        entities=plan_result.entities,
        sub_queries=[SubQuery(text=query, domain_hint=mapped_domain)],
    )


class Pipeline:
    def __init__(self) -> None:
        self.context_manager = ConversationContextManager()
        self.policy_store = PolicyStore()
        self.evaluation_store = EvaluationStore()
        self.feedback_store = FeedbackStore()

    def handle_query(self, session_id: str, query: str, role: str | None = None) -> PipelineResult:
        # Stage 1: Conversation Context Manager
        context_state = self.context_manager.build_context(session_id, role=role)

        # Stage 2: Planner / Intent Understanding
        plan_result = planner.plan(query)
        plan_result = apply_role_disambiguation(query, plan_result, context_state.role)

        traces: list[SubQueryTrace] = []
        answer_sections: list[tuple[str, str]] = []

        for sub_query in plan_result.sub_queries:
            # Stage 3: Evidence Fusion Engine (scores every domain)
            retrieved_by_domain = retrieve_all_domains(sub_query.text)
            fusion_scores = fuse(context_state, retrieved_by_domain, self.policy_store)

            # Stage 4: Adaptive Routing
            route_decision: RouteDecision = route(sub_query, fusion_scores)

            agent_answer = agents.answer(
                route_decision.domain,
                sub_query.text,
                retrieved=retrieved_by_domain[route_decision.domain],
            )

            # Stage 5: RAG Evaluation Layer
            eval_result = evaluate(sub_query.text, agent_answer.text, agent_answer.sources)
            self.evaluation_store.log(
                {
                    "session_id": session_id,
                    "query": sub_query.text,
                    "domain": route_decision.domain,
                    "scores": eval_result.scores,
                    "overall_score": eval_result.overall_score,
                    "flags": eval_result.flags,
                }
            )

            # Stage 6: Human-in-the-Loop
            human_result = review(
                sub_query.text,
                route_decision.domain,
                agent_answer.text,
                eval_result,
                self.feedback_store,
                self.policy_store,
            )

            answer_sections.append((route_decision.domain, human_result.final_text))
            traces.append(
                SubQueryTrace(
                    sub_query=sub_query.text,
                    domain=route_decision.domain,
                    low_confidence=route_decision.low_confidence,
                    fusion_scores=fusion_scores,
                    eval_result=eval_result,
                    human_result=human_result,
                )
            )

        # Stage 7: Output
        final_answer = self._compose_answer(answer_sections)
        self.context_manager.record_turn(session_id, query, plan_result.intent, final_answer)

        return PipelineResult(final_answer=final_answer, intent=plan_result.intent, traces=traces)

    @staticmethod
    def _compose_answer(sections: list[tuple[str, str]]) -> str:
        if len(sections) == 1:
            return sections[0][1]
        return "\n\n".join(f"[{domain.upper()}]\n{text}" for domain, text in sections)
