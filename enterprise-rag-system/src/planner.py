"""Stage 2: Planner / Intent Understanding.

Intent Detection, Entity Extraction, and Query Decomposition, as boxed in
the architecture. Keyword heuristics are tried first (fast, deterministic,
and reliable enough for three well-separated domains); the local LLM is
only invoked when heuristics don't produce a confident answer, since a 3B
model run locally is comparatively slow and worth minimizing calls to.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.llm import chat_json

_DOMAIN_KEYWORDS = {
    "hr": [
        "employee", "staff", "recruit", "pension", "leave", "workforce",
        "hr ", "human resource", "onboarding", "performance review",
        "disciplinary", "grievance", "diversity", "payroll", "career",
        "training", "wellbeing",
    ],
    "finance": [
        "budget", "expenditure", "accounting", "audit", "financial",
        "treasury", "spending", "procurement", "tax", "invoice",
        "chart of accounts", "estimate", "fiscal", "reporting", "finance",
    ],
    "it": [
        "security", "access control", "password", "authentication",
        "encryption", "network", "system", "nist", "control", "incident",
        "vulnerability", "firewall", "privacy", "account management",
        "audit log", "risk assessment",
    ],
}


@dataclass
class SubQuery:
    text: str
    domain_hint: str


@dataclass
class PlanResult:
    intent: str  # one of the domains, "general", or "multi_domain"
    entities: list[str]
    sub_queries: list[SubQuery]


def _keyword_scores(query: str) -> dict[str, int]:
    lowered = query.lower()
    return {
        domain: sum(1 for kw in keywords if kw in lowered)
        for domain, keywords in _DOMAIN_KEYWORDS.items()
    }


def classify_intent(query: str) -> str:
    scores = _keyword_scores(query)
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_domain, top_score = ranked[0]
    second_score = ranked[1][1]

    if top_score == 0:
        return _classify_intent_llm(query)
    if top_score > second_score:
        return top_domain
    # Tie between two or more domains -> genuinely multi-domain query.
    return "multi_domain"


def _classify_intent_llm(query: str) -> str:
    prompt = (
        "Classify the user's question into exactly one category: "
        '"hr", "finance", "it", "multi_domain", or "general".\n'
        "hr = employee/people/workforce policy. finance = budgeting/accounting/"
        "spending. it = IT security/access controls/technical systems. "
        "multi_domain = clearly spans more than one of those. general = none apply.\n\n"
        f"Question: {query}\n\n"
        'Respond with only JSON: {"domain": "<category>"}'
    )
    try:
        result = chat_json(prompt)
        domain = result.get("domain", "general")
        if domain in (*_DOMAIN_KEYWORDS, "multi_domain", "general"):
            return domain
    except Exception:
        pass
    return "general"


def extract_entities(query: str) -> list[str]:
    prompt = (
        "Extract up to 5 key entities or terms (policy names, control IDs, "
        "roles, specific topics) from this question that would help search "
        "a document index. Return only JSON: "
        '{"entities": ["...", "..."]}\n\n'
        f"Question: {query}"
    )
    try:
        result = chat_json(prompt)
        entities = result.get("entities", [])
        return [str(e) for e in entities][:5]
    except Exception:
        return []


_SPLIT_PATTERN = re.compile(r"\band also\b|\band\b(?=.*\?)|;", re.IGNORECASE)


def decompose_query(query: str, intent: str) -> list[SubQuery]:
    """Splits a multi-domain query into per-domain sub-queries. Single-domain
    queries pass through unchanged as a single sub-query."""
    if intent != "multi_domain":
        return [SubQuery(text=query, domain_hint=intent)]

    parts = [p.strip(" ?.") for p in _SPLIT_PATTERN.split(query) if p.strip(" ?.")]
    if len(parts) < 2:
        # Heuristic split failed to find a boundary; fall back to asking the
        # LLM to split it directly rather than guessing further.
        return _decompose_query_llm(query)

    sub_queries = []
    for part in parts:
        domain = classify_intent(part)
        if domain == "multi_domain":
            domain = "general"
        sub_queries.append(SubQuery(text=part, domain_hint=domain))
    return sub_queries


def _decompose_query_llm(query: str) -> list[SubQuery]:
    prompt = (
        "This question spans more than one domain among hr, finance, it. "
        "Split it into the minimum number of self-contained sub-questions, "
        "one per domain it touches. Return only JSON: "
        '{"sub_queries": [{"text": "...", "domain": "hr|finance|it"}, ...]}\n\n'
        f"Question: {query}"
    )
    try:
        result = chat_json(prompt)
        items = result.get("sub_queries", [])
        parsed = [
            SubQuery(text=item["text"], domain_hint=item.get("domain", "general"))
            for item in items
            if item.get("text")
        ]
        if parsed:
            return parsed
    except Exception:
        pass
    return [SubQuery(text=query, domain_hint="general")]


def plan(query: str) -> PlanResult:
    intent = classify_intent(query)
    entities = extract_entities(query)
    sub_queries = decompose_query(query, intent)
    return PlanResult(intent=intent, entities=entities, sub_queries=sub_queries)
