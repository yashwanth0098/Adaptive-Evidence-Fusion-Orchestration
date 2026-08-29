"""Domain RAG agents targeted by Adaptive Routing (stage 4): HR RAG/Agent,
IT RAG/Agent, Finance RAG/Agent.

Each agent answers strictly from its own domain's retrieved chunks and
reports which chunks it drew on, so stage 5 (RAG Evaluation Layer) can
score Source Attribution and Faithfulness against real citations.
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document

import config
from src.llm import chat
from src.retrieval import retrieve

_SYSTEM_PROMPT_TEMPLATE = (
    "You are an enterprise assistant answering questions strictly from the "
    "{label} policy document excerpts provided below. Only use the provided "
    "context — if it doesn't contain the answer, say so plainly instead of "
    "guessing. Cite the source chunk number(s) you used in square brackets, "
    "e.g. [chunk 3], at the end of relevant sentences.\n\n"
    "Context:\n{context}"
)


@dataclass
class AgentAnswer:
    domain: str
    text: str
    sources: list[Document]


def _format_context(docs: list[Document]) -> str:
    blocks = []
    for doc in docs:
        chunk_id = doc.metadata.get("chunk_id", "?")
        page = doc.metadata.get("page", "?")
        blocks.append(f"[chunk {chunk_id}, page {page}]\n{doc.page_content}")
    return "\n\n".join(blocks)


def answer(domain: str, query_text: str, retrieved: list[tuple[Document, float]] | None = None) -> AgentAnswer:
    if retrieved is None:
        retrieved = retrieve(domain, query_text)

    docs = [doc for doc, _score in retrieved]
    system_prompt = _SYSTEM_PROMPT_TEMPLATE.format(
        label=config.DOMAIN_LABELS[domain],
        context=_format_context(docs) if docs else "(no matching context found)",
    )
    response_text = chat(query_text, system=system_prompt)
    return AgentAnswer(domain=domain, text=response_text, sources=docs)
