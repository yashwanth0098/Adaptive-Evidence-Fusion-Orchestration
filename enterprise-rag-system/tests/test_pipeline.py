"""Unit tests for the parts of the pipeline that don't require Ollama to be
running: fusion-score math, planner heuristics, and the JSON/JSONL-backed
stores. Anything that calls the LLM (planner LLM fallback, agents,
evaluator's faithfulness/answer_relevance) is out of scope here — see
docs/architecture.md's "Open decisions" for the plan around integration
tests that do talk to a live Ollama instance.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.documents import Document

import config
from src.context_manager import ContextState
from src.fusion_engine import fuse
from src.pipeline import apply_role_disambiguation
from src.planner import PlanResult, SubQuery, classify_intent, decompose_query
from src.role_mapping import load_role_domain_map
from src.stores.evaluation_store import EvaluationStore
from src.stores.feedback_store import FeedbackStore
from src.stores.policy_store import PolicyStore


def _fake_doc(domain: str, chunk_id: int) -> Document:
    return Document(page_content=f"{domain} content {chunk_id}", metadata={"domain": domain, "chunk_id": chunk_id})


class TestPlannerHeuristics:
    def test_classify_intent_hr_keywords(self):
        assert classify_intent("What is the policy on employee grievance procedures?") == "hr"

    def test_classify_intent_finance_keywords(self):
        assert classify_intent("How are budget estimates and public spending audited?") == "finance"

    def test_classify_intent_it_keywords(self):
        assert classify_intent("What are the account management access control requirements?") == "it"

    def test_decompose_single_domain_passthrough(self):
        sub_queries = decompose_query("What is the pension policy?", "hr")
        assert len(sub_queries) == 1
        assert sub_queries[0].domain_hint == "hr"


class TestFusionEngine:
    def test_fuse_prefers_domain_with_better_signals(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, "POLICY_STORE_PATH", tmp_path / "policy.json")
        policy_store = PolicyStore()

        context_state = ContextState(session_id="s1", focus_domain="hr")
        retrieved_by_domain = {
            "hr": [(_fake_doc("hr", 0), 0.9), (_fake_doc("hr", 1), 0.4)],
            "finance": [(_fake_doc("finance", 0), 0.3)],
            "it": [],
        }

        scores = fuse(context_state, retrieved_by_domain, policy_store)

        assert scores[0].domain == "hr"
        assert scores[0].fused_score > scores[-1].fused_score
        assert set(scores[0].breakdown) == set(config.DEFAULT_FUSION_WEIGHTS)

    def test_fuse_handles_all_empty_domains(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, "POLICY_STORE_PATH", tmp_path / "policy.json")
        policy_store = PolicyStore()
        context_state = ContextState(session_id="s1")
        retrieved_by_domain = {"hr": [], "finance": [], "it": []}

        scores = fuse(context_state, retrieved_by_domain, policy_store)
        assert len(scores) == 3
        assert all(0.0 <= s.fused_score <= 1.0 for s in scores)


class TestPolicyStore:
    def test_apply_feedback_moves_stats_towards_observation(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, "POLICY_STORE_PATH", tmp_path / "policy.json")
        store = PolicyStore()

        before = store.domain_stats("hr")["historical_success"]
        store.apply_feedback("hr", overall_score=1.0, was_negative=False)
        after = store.domain_stats("hr")["historical_success"]

        assert after > before

    def test_apply_feedback_persists_across_instances(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, "POLICY_STORE_PATH", tmp_path / "policy.json")
        PolicyStore().apply_feedback("finance", overall_score=0.9, was_negative=False)

        reloaded = PolicyStore()
        assert reloaded.domain_stats("finance")["observations"] == 1


class TestRoleDomainMapping:
    def test_mapped_roles_resolve_to_their_domain(self):
        mapping = load_role_domain_map()
        assert mapping["hr"] == "hr"
        assert mapping["finance"] == "finance"
        assert mapping["it"] == "it"

    def test_unmapped_role_is_none(self):
        # "sales" is deliberately left unmapped in the CSV: none of the three
        # domain corpora cover sales, so the system should not guess one.
        assert load_role_domain_map()["sales"] is None


class TestFusionEngineRoleAffinity:
    def test_role_affinity_biases_fused_score_towards_matching_domain(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, "POLICY_STORE_PATH", tmp_path / "policy.json")
        policy_store = PolicyStore()

        # Identical semantic signal for every domain -> role_affinity should be
        # the deciding factor, matching the real "risk management process"
        # ambiguity found in HR.pdf / Finance.pdf / IT_reduced.pdf.
        retrieved_by_domain = {
            "hr": [(_fake_doc("hr", 0), 0.6)],
            "finance": [(_fake_doc("finance", 0), 0.6)],
            "it": [(_fake_doc("it", 0), 0.6)],
        }

        context_state = ContextState(session_id="s1", role="it")
        scores = fuse(context_state, retrieved_by_domain, policy_store)
        assert scores[0].domain == "it"
        assert scores[0].breakdown["role_affinity"] == 1.0

    def test_unmapped_role_does_not_bias_any_domain(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, "POLICY_STORE_PATH", tmp_path / "policy.json")
        policy_store = PolicyStore()
        retrieved_by_domain = {
            "hr": [(_fake_doc("hr", 0), 0.6)],
            "finance": [(_fake_doc("finance", 0), 0.6)],
            "it": [(_fake_doc("it", 0), 0.6)],
        }

        context_state = ContextState(session_id="s1", role="sales")
        scores = fuse(context_state, retrieved_by_domain, policy_store)
        assert all(s.breakdown["role_affinity"] == 0.5 for s in scores)


class TestRoleDisambiguation:
    def test_ambiguous_query_narrows_to_role_domain(self):
        plan_result = PlanResult(
            intent="multi_domain",
            entities=[],
            sub_queries=[
                SubQuery(text="What is the risk management process in hr?", domain_hint="hr"),
                SubQuery(text="What is the risk management process in finance?", domain_hint="finance"),
                SubQuery(text="What is the risk management process in it?", domain_hint="it"),
            ],
        )

        result = apply_role_disambiguation("What is the risk management process?", plan_result, role="it")

        assert result.intent == "it"
        assert len(result.sub_queries) == 1
        assert result.sub_queries[0].domain_hint == "it"
        assert result.sub_queries[0].text == "What is the risk management process?"

    def test_unmapped_role_leaves_fan_out_untouched(self):
        plan_result = PlanResult(
            intent="multi_domain",
            entities=[],
            sub_queries=[
                SubQuery(text="sub 1", domain_hint="hr"),
                SubQuery(text="sub 2", domain_hint="finance"),
            ],
        )

        result = apply_role_disambiguation("original query", plan_result, role="sales")
        assert result is plan_result

    def test_single_domain_intent_is_unaffected_by_role(self):
        plan_result = PlanResult(intent="hr", entities=[], sub_queries=[SubQuery(text="q", domain_hint="hr")])
        result = apply_role_disambiguation("q", plan_result, role="it")
        assert result is plan_result


class TestJsonlStores:
    def test_evaluation_store_round_trip(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, "EVALUATION_STORE_PATH", tmp_path / "eval.jsonl")
        store = EvaluationStore()
        store.log({"query": "q1", "overall_score": 0.8})
        assert store.all_records() == [{"query": "q1", "overall_score": 0.8}]

    def test_feedback_store_round_trip(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, "FEEDBACK_STORE_PATH", tmp_path / "feedback.jsonl")
        store = FeedbackStore()
        store.log({"query": "q1", "approved": True})
        assert store.all_records() == [{"query": "q1", "approved": True}]
