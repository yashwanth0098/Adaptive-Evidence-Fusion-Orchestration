"""Loads and chunks each domain's source PDF into LangChain Documents."""

from __future__ import annotations

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config


def load_domain_documents(domain: str) -> list[Document]:
    """Load and chunk the single PDF backing `domain`, tagging every chunk
    with domain/source metadata used later by retrieval and citations."""
    if domain not in config.DOMAINS:
        raise ValueError(f"Unknown domain {domain!r}; expected one of {list(config.DOMAINS)}")

    pdf_path = config.INPUT_FILES_DIR / config.DOMAINS[domain]
    if not pdf_path.exists():
        raise FileNotFoundError(f"Expected source document at {pdf_path}")

    pages = PyPDFLoader(str(pdf_path)).load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(pages)

    for i, chunk in enumerate(chunks):
        chunk.metadata["domain"] = domain
        chunk.metadata["source_file"] = config.DOMAINS[domain]
        chunk.metadata["chunk_id"] = i

    return chunks
