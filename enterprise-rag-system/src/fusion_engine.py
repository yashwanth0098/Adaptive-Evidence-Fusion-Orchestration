"""Stage 3: Evidence Fusion Engine.

Scores every domain on the six signals shown in the architecture and
combines them via the Fusion Scoring Model (here: a weighted sum using the
Policy Store's weights — "weighted", the simpler of the diagram's
"Weighted / Learned" pair, per the simplified-scope decision). Also emits
the per-signal breakdown so it can be sent to Observability & Analytics
(logging/tracing) without recomputation.
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document

from src.context_manager import ContextState
from src.retrieval import domain_size
from src.role_mapping import load_role_domain_map
from src.stores.policy_store import PolicyStore

import config


@dataclass
class FusionScore:
    domain: str
    fused_score: float
    breakdown: dict[str, float]


def _context_relevance(domain: str, context_state: ContextState) -> float:
    if context_state.focus_domain is None:
        return 0.5  # no prior turn to compare against -> neutral
    return 1.0 if domain == context_state.focus_domain else 0.2


def _role_affinity(domain: str, role: str | None) -> float:
    """1.0 if the requester's role maps to this domain, 0.0 if it maps to a
    different concrete domain, 0.5 (neutral) if the role is unset or has no
    domain mapping (e.g. "sales" — deliberately left unmapped in
    docs/role_domain_mapping.csv rather than guessed)."""
    if not role:
        return 0.5
    mapped = load_role_domain_map().get(role.lower())
    if mapped is None:
        return 0.5
    return 1.0 if domain == mapped else 0.0


def _latency_scores(domains: list[str]) -> dict[str, float]:
    sizes = {d: domain_size(d) for d in domains}
    max_size = max(sizes.values()) if sizes else 0
    if max_size == 0:
        return {d: 1.0 for d in domains}
    # Smaller corpus -> lower expected retrieval/generation latency -> higher score.
    return {d: 1.0 - (sizes[d] / max_size) * 0.5 for d in domains}


def fuse(
    context_state: ContextState,
    retrieved_by_domain: dict[str, list[tuple[Document, float]]],
    policy_store: PolicyStore,
) -> list[FusionScore]:
    domains = list(retrieved_by_domain)
    weights = policy_store.fusion_weights()
    latency_scores = _latency_scores(domains)

    results = []
    for domain in domains:
        hits = retrieved_by_domain[domain]
        top_score = hits[0][1] if hits else 0.0
        second_score = hits[1][1] if len(hits) > 1 else 0.0
        stats = policy_store.domain_stats(domain)

        breakdown = {
            "semantic_relevance": top_score,
            "context_relevance": _context_relevance(domain, context_state),
            "historical_success": stats["historical_success"],
            "retrieval_confidence": max(top_score - second_score, 0.0) if hits else 0.0,
            "latency": latency_scores[domain],
            "previous_failures": 1.0 - stats["failure_rate"],
            "role_affinity": _role_affinity(domain, context_state.role),
        }
        fused = sum(weights[sig] * value for sig, value in breakdown.items())
        results.append(FusionScore(domain=domain, fused_score=fused, breakdown=breakdown))

    return sorted(results, key=lambda r: r.fused_score, reverse=True)
