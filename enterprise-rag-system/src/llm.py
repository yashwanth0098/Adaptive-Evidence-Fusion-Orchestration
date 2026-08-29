"""Thin wrapper around the local Ollama models used across every stage.

Kept in one place so swapping the chat/embedding model only means editing
config.py, not every stage that calls an LLM.
"""

from __future__ import annotations

import json
import re

from langchain_ollama import ChatOllama, OllamaEmbeddings

import config

_chat_model: ChatOllama | None = None
_embeddings_model: OllamaEmbeddings | None = None


def get_chat_model() -> ChatOllama:
    global _chat_model
    if _chat_model is None:
        _chat_model = ChatOllama(
            model=config.OLLAMA_CHAT_MODEL,
            base_url=config.OLLAMA_HOST,
            temperature=0.2,
        )
    return _chat_model


def get_embeddings_model() -> OllamaEmbeddings:
    global _embeddings_model
    if _embeddings_model is None:
        _embeddings_model = OllamaEmbeddings(
            model=config.OLLAMA_EMBED_MODEL,
            base_url=config.OLLAMA_HOST,
        )
    return _embeddings_model


def chat(prompt: str, system: str | None = None) -> str:
    """Single-turn completion. Returns the raw text response."""
    messages = []
    if system:
        messages.append(("system", system))
    messages.append(("human", prompt))
    response = get_chat_model().invoke(messages)
    return response.content.strip()


def chat_json(prompt: str, system: str | None = None) -> dict:
    """Ask the model for JSON and parse it, tolerating markdown fences and
    stray prose around the object (small local models rarely emit clean
    JSON on the first try)."""
    raw = chat(prompt, system=system)
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in model output: {raw!r}")
    return json.loads(match.group(0))
