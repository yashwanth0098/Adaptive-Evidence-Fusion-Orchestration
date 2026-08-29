"""Loads the per-domain FAISS indices (built by src.ingestion.build_index)
and exposes similarity search used by both the Evidence Fusion Engine
(stage 3, to score candidate domains) and the domain RAG agents (stage 4,
to actually answer)."""

from __future__ import annotations

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

import config
from src.llm import get_embeddings_model

_indices: dict[str, FAISS] = {}


def _load_index(domain: str) -> FAISS:
    if domain not in _indices:
        index_dir = config.VECTOR_STORE_DIR / domain
        if not index_dir.exists():
            raise FileNotFoundError(
                f"No FAISS index for domain {domain!r} at {index_dir}. "
                "Run `python -m src.ingestion.build_index` first."
            )
        _indices[domain] = FAISS.load_local(
            str(index_dir),
            get_embeddings_model(),
            allow_dangerous_deserialization=True,
        )
    return _indices[domain]


def retrieve(domain: str, query: str, k: int = config.RETRIEVAL_TOP_K) -> list[tuple[Document, float]]:
    """Returns (document, similarity_score) pairs, highest similarity first.
    FAISS returns L2 distance by default via similarity_search_with_score;
    we convert to a 0-1-ish similarity for use by the fusion engine."""
    index = _load_index(domain)
    results = index.similarity_search_with_score(query, k=k)
    return [(doc, 1.0 / (1.0 + dist)) for doc, dist in results]


def domain_size(domain: str) -> int:
    """Number of chunks indexed for a domain — used by the fusion engine as
    a cheap proxy for expected retrieval/generation latency."""
    try:
        return _load_index(domain).index.ntotal
    except FileNotFoundError:
        return 0


def retrieve_all_domains(
    query: str, k: int = config.RETRIEVAL_TOP_K
) -> dict[str, list[tuple[Document, float]]]:
    out = {}
    for domain in config.DOMAINS:
        try:
            out[domain] = retrieve(domain, query, k=k)
        except FileNotFoundError:
            out[domain] = []
    return out
