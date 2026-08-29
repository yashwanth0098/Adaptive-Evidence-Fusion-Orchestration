"""Builds one FAISS index per domain from its source PDF.

Run as: python -m src.ingestion.build_index [domain ...]
With no arguments, (re)builds every domain in config.DOMAINS.
"""

from __future__ import annotations

import sys

from langchain_community.vectorstores import FAISS

import config
from src.llm import get_embeddings_model
from src.ingestion.loader import load_domain_documents


def build_domain_index(domain: str) -> None:
    print(f"[{domain}] loading + chunking {config.DOMAINS[domain]} ...")
    chunks = load_domain_documents(domain)
    print(f"[{domain}] {len(chunks)} chunks; embedding with {config.OLLAMA_EMBED_MODEL} ...")

    store = FAISS.from_documents(chunks, get_embeddings_model())

    out_dir = config.VECTOR_STORE_DIR / domain
    out_dir.mkdir(parents=True, exist_ok=True)
    store.save_local(str(out_dir))
    print(f"[{domain}] saved index -> {out_dir} ({len(chunks)} vectors)")


def main(domains: list[str] | None = None) -> None:
    targets = domains or list(config.DOMAINS)
    for domain in targets:
        build_domain_index(domain)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
