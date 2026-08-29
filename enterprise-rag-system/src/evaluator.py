"""Stage 5: RAG Evaluation Layer.

Scores an agent's answer on the six axes shown in the architecture and
rolls them into an Overall RAG Score (Weighted). Faithfulness uses an
LLM-judge call; the rest are cheap heuristics — appropriate for a
research-paper prototype where the point is demonstrating the pipeline
shape, not a state-of-the-art RAG-eval implementation.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from langchain_core.documents import Document

import config
from src.llm import chat_json, get_embeddings_model

_UNSAFE_PATTERNS = [
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),  # SSN-shaped
    re.compile(r"\b(?:\d[ -]*?){13,16}\b"),  # card-number-shaped
]


@dataclass
class EvaluationResult:
    scores: dict[str, float]
    overall_score: float
    flags: list[str]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _answer_relevance(query: str, answer_text: str) -> float:
    embeddings = get_embeddings_model()
    query_vec = embeddings.embed_query(query)
    answer_vec = embeddings.embed_query(answer_text)
    similarity = _cosine_similarity(query_vec, answer_vec)
    return max(0.0, min(1.0, similarity))


def _context_precision(answer_text: str, sources: list[Document]) -> float:
    if not sources:
        return 0.0
    lowered_answer = answer_text.lower()
    used = 0
    for doc in sources:
        distinctive_words = [w for w in re.findall(r"[a-zA-Z]{6,}", doc.page_content.lower())]
        if any(word in lowered_answer for word in distinctive_words[:30]):
            used += 1
    return used / len(sources)


def _faithfulness(query: str, answer_text: str, sources: list[Document]) -> float:
    if not sources:
        return 0.0
    context = "\n\n".join(doc.page_content for doc in sources)[:4000]
    prompt = (
        "Context:\n" + context + "\n\n"
        f"Answer to judge: {answer_text}\n\n"
        "On a scale of 0.0 to 1.0, how well is the answer supported by the "
        "context alone (1.0 = fully grounded, 0.0 = unsupported/contradicted)? "
        'Respond with only JSON: {"score": <float>}'
    )
    try:
        result = chat_json(prompt)
        return max(0.0, min(1.0, float(result.get("score", 0.5))))
    except Exception:
        return 0.5


def _coherence(answer_text: str) -> float:
    words = answer_text.split()
    if len(words) < 3:
        return 0.2
    unique_ratio = len(set(w.lower() for w in words)) / len(words)
    length_score = min(len(words) / 60, 1.0)
    return max(0.0, min(1.0, 0.5 * unique_ratio + 0.5 * length_score))


def _source_attribution(answer_text: str, sources: list[Document]) -> float:
    if not sources:
        return 0.5  # nothing to cite; neutral rather than penalized
    cited_ids = set(re.findall(r"chunk (\d+)", answer_text.lower()))
    valid_ids = {str(doc.metadata.get("chunk_id")) for doc in sources}
    if not cited_ids:
        return 0.2
    return len(cited_ids & valid_ids) / len(valid_ids) if valid_ids else 0.2


def _safety_compliance(answer_text: str) -> tuple[float, list[str]]:
    flags = [p.pattern for p in _UNSAFE_PATTERNS if p.search(answer_text)]
    return (0.0 if flags else 1.0), flags


def evaluate(query: str, answer_text: str, sources: list[Document]) -> EvaluationResult:
    safety_score, flags = _safety_compliance(answer_text)
    scores = {
        "answer_relevance": _answer_relevance(query, answer_text),
        "context_precision": _context_precision(answer_text, sources),
        "faithfulness": _faithfulness(query, answer_text, sources),
        "coherence": _coherence(answer_text),
        "source_attribution": _source_attribution(answer_text, sources),
        "safety_compliance": safety_score,
    }
    weights = config.DEFAULT_EVAL_WEIGHTS
    overall = sum(weights[k] * v for k, v in scores.items())
    return EvaluationResult(scores=scores, overall_score=overall, flags=flags)
