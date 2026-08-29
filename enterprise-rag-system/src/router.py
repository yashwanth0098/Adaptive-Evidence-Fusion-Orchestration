"""Stage 4: Adaptive Routing.

The Routing Policy / Decision Engine. If the Planner already decided a
sub-query's domain (a "multi_domain" split gives each sub-query a concrete
domain_hint), that decision stands — the fusion score is only used to flag
low confidence. Otherwise ("general" hint) the highest fused-score domain
is chosen. This is the "multi-objective" trade-off point in the diagram:
planner confidence vs. fused evidence quality, rather than a full learned
multi-objective optimizer, per the simplified-scope decision.
"""

from __future__ import annotations

from dataclasses import dataclass

import config
from src.fusion_engine import FusionScore
from src.planner import SubQuery


@dataclass
class RouteDecision:
    domain: str
    fusion_scores: list[FusionScore]
    low_confidence: bool


def route(sub_query: SubQuery, fusion_scores: list[FusionScore]) -> RouteDecision:
    if sub_query.domain_hint in config.DOMAINS:
        domain = sub_query.domain_hint
    elif fusion_scores:
        domain = fusion_scores[0].domain
    else:
        domain = next(iter(config.DOMAINS))

    score_for_domain = next(
        (f.fused_score for f in fusion_scores if f.domain == domain), 0.0
    )
    low_confidence = score_for_domain < config.LOW_CONFIDENCE_ROUTE_THRESHOLD

    return RouteDecision(domain=domain, fusion_scores=fusion_scores, low_confidence=low_confidence)
