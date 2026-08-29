"""Central configuration for the enterprise RAG system.

Everything path/model/weight related lives here so the pipeline stages stay
free of hardcoded literals. See CLAUDE.md for the reasoning behind the
default choices (local Ollama, FAISS, simplified full pipeline).
"""

from __future__ import annotations

from pathlib import Path

# --- Paths -----------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_FILES_DIR = PROJECT_ROOT.parent / "input_files"
VECTOR_STORE_DIR = PROJECT_ROOT / "data" / "vector_store"
RUNTIME_DIR = PROJECT_ROOT / "data" / "runtime"

CONVERSATION_STORE_PATH = RUNTIME_DIR / "conversations.json"
POLICY_STORE_PATH = RUNTIME_DIR / "policy_store.json"
EVALUATION_STORE_PATH = RUNTIME_DIR / "evaluation_log.jsonl"
FEEDBACK_STORE_PATH = RUNTIME_DIR / "feedback_log.jsonl"
ROLE_DOMAIN_MAP_PATH = PROJECT_ROOT / "docs" / "role_domain_mapping.csv"

# --- Domains -----------------------------------------------------------------
# Maps each domain agent (Adaptive Routing targets in the architecture) to its
# source document under input_files/.

DOMAINS: dict[str, str] = {
    "hr": "HR.pdf",
    "finance": "Finance.pdf",
    "it": "IT_reduced.pdf",
}

DOMAIN_LABELS = {
    "hr": "HR (GovS 003: People)",
    "finance": "Finance (GovS 006: Finance)",
    "it": "IT / Security (NIST SP 800-53A Rev. 5)",
}

# --- Models (local, via Ollama) ---------------------------------------------

OLLAMA_HOST = "http://localhost:11434"
OLLAMA_CHAT_MODEL = "llama3.2"
OLLAMA_EMBED_MODEL = "nomic-embed-text"

# --- Ingestion ---------------------------------------------------------------

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
RETRIEVAL_TOP_K = 4

# --- Evidence Fusion Engine (stage 3) ----------------------------------------
# Default weights for the fusion signals. The Policy Store persists a
# (possibly nudged-by-feedback) copy of these; this is only the seed.
#
# role_affinity is a 7th signal beyond the architecture diagram's original
# six — added to let the requester's role/department disambiguate queries
# that are textually identical but mean different things per domain (e.g.
# "risk management process" for HR vs. Finance vs. IT). See
# src/role_mapping.py and docs/role_domain_mapping.csv.

DEFAULT_FUSION_WEIGHTS = {
    "semantic_relevance": 0.25,
    "context_relevance": 0.10,
    "historical_success": 0.15,
    "retrieval_confidence": 0.10,
    "latency": 0.05,
    "previous_failures": 0.15,
    "role_affinity": 0.20,
}

# --- RAG Evaluation Layer (stage 5) ------------------------------------------

DEFAULT_EVAL_WEIGHTS = {
    "answer_relevance": 0.25,
    "context_precision": 0.15,
    "faithfulness": 0.25,
    "coherence": 0.10,
    "source_attribution": 0.15,
    "safety_compliance": 0.10,
}

# --- Adaptive Routing (stage 4) ----------------------------------------------
# Fused scores below this are flagged low-confidence for downstream review.

LOW_CONFIDENCE_ROUTE_THRESHOLD = 0.35

# --- Human-in-the-Loop (stage 6) ---------------------------------------------
# Overall RAG scores below this trigger a human review prompt instead of
# auto-approval.

HUMAN_REVIEW_THRESHOLD = 0.60

# --- Conversation Context Manager (stage 1) ----------------------------------

MAX_CONTEXT_TURNS = 5
