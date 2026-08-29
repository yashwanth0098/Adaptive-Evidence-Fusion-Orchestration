# Enterprise Multi-Agent RAG System

An adaptive, multi-agent Retrieval-Augmented Generation (RAG) system for enterprise
knowledge management, built around three domain knowledge bases — **HR**, **IT**, and
**Finance** — with evidence fusion, adaptive routing, automated RAG evaluation, and a
human-in-the-loop feedback layer for continuous learning.

This project implements the architecture designed for Review-1 of the research paper.

**Status**: end-to-end verified. All 7 stages run against live local Ollama models —
tested with single-domain HR/Finance/IT queries and a multi-domain query that gets
decomposed and answered by two agents in one turn. `pytest tests/` passes (10/10) for
the pure-logic pieces. Runtime stores (`data/runtime/`) start empty for you.

## Source knowledge documents

Located in [`../input_files/`](../input_files/):

| File | Domain | Source |
|---|---|---|
| `HR.pdf` | HR | UK Government Functional Standard — *GovS 003: People*, v2.1 (15 May 2025) |
| `Finance.pdf` | Finance | UK Government Functional Standard — *GovS 006: Finance*, v3.1 (31 July 2024) |
| `IT_reduced.pdf` | IT | *NIST SP 800-53A Rev. 5* — Assessing Security and Privacy Controls in Information Systems and Organizations |

## Architecture overview

The system follows a 7-stage pipeline (see [`docs/architecture.md`](docs/architecture.md)
for the full breakdown, derived from the system design diagram):

1. **Conversation Context Manager** — tracks session history, aggregates prior turns and
   user profile into a context state, and pulls contextual info from the knowledge sources.
2. **Planner / Intent Understanding** — intent detection, entity extraction, and query
   decomposition for multi-part questions.
3. **Evidence Fusion Engine** — scores candidate evidence on semantic relevance, context
   relevance, historical success rate, retrieval confidence, latency, and past failures,
   combined via a weighted/learned fusion scoring model.
4. **Adaptive Routing** — a multi-objective routing policy sends the query to the
   HR, IT, or Finance RAG agent (or a combination).
5. **RAG Evaluation Layer** — scores each answer on relevance, context precision,
   faithfulness/groundedness, coherence, source attribution, and safety/compliance,
   rolled into an overall weighted RAG score.
6. **Human-in-the-Loop** — reviewers validate, correct, and approve/override answers via
   a reviewer portal; corrections feed a continuous-learning loop back into stage 1.
7. **Output** — final response returned to the user.

Supporting systems: a **Vector Store** + knowledge base for retrieval, an **Evaluation
Store**, **Feedback Store**, and **Policy Store**, plus cross-cutting infrastructure
(auth, API gateway, cache, monitoring, secrets management).

## Requester-identity disambiguation (role-based routing)

The same literal question can mean different things depending on which team is asking
— confirmed for real in this dataset: **"risk"** appears in all three documents but
means workforce risk (HR), risk appetite/audit-and-risk (Finance), and security/privacy
risk assessment (IT/NIST). A pure semantic-similarity router can't tell these apart
reliably, and a typical multi-domain RAG system either guesses wrong or answers from
every domain regardless of who's asking.

This system adds a 7th Fusion Engine signal, `role_affinity`, driven by
[`docs/role_domain_mapping.csv`](docs/role_domain_mapping.csv):

```bash
python main.py --role it        # Ashok, software team -> ambiguous queries resolve to IT only
python main.py --role finance   # Priya, finance team   -> resolve to Finance only
python main.py --role hr        # Meera, HR team        -> resolve to HR only
python main.py --role sales     # Santosh, sales team    -> unmapped; falls back to
                                 #   answering from all plausible domains rather than
                                 #   guessing, since none of the three corpora cover sales
```

Without `--role`, or for a role not in the CSV, an ambiguous query still falls back to
the original fan-out behavior (answer from every plausible domain). The override only
kicks in when the Planner has already flagged a query as genuinely ambiguous
(`intent == "multi_domain"`) — a query the Planner can already classify confidently
(e.g. "what is the pension policy?") is untouched by role. See
`apply_role_disambiguation()` in `src/pipeline.py`.

## Tech stack

Fully local and free — no API keys required:

- **LLM**: [Ollama](https://ollama.com/) running `llama3.2` (chat) and `nomic-embed-text` (embeddings)
- **Vector store**: FAISS (local, on-disk indices in `data/vector_store/`)
- **Orchestration**: plain Python (no LangGraph/agent framework — each pipeline stage
  is a small module in `src/`, wired together in `src/pipeline.py`)
- Scope: the full 7-stage pipeline is implemented, with the model-based stages
  (fusion weighting, RAG evaluation, feedback learning) kept as simple
  weighted/heuristic scoring rather than trained models — see `CLAUDE.md` for the
  reasoning.

## Setup

```bash
# 1. Ollama must be installed and running, with the two models pulled:
ollama pull llama3.2
ollama pull nomic-embed-text

# 2. Create a virtual environment and install dependencies
python -m venv .venv
./.venv/Scripts/activate        # PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3. Build the FAISS indices from the three source PDFs (run once, or whenever
#    input_files/*.pdf changes)
python scripts/ingest.py

# 4. Chat with the system
python main.py               # interactive
python main.py --verbose     # also prints fusion scores / eval scores / routing per turn
```

Run the test suite (pure logic only — no live Ollama needed):

```bash
pytest tests/ -v
```

## Project structure

```
enterprise-rag-system/
├── README.md
├── CLAUDE.md
├── config.py                  # all paths, model names, weights in one place
├── requirements.txt
├── main.py                    # CLI chat entrypoint
├── docs/
│   └── architecture.md        # full transcription of the design diagram
├── scripts/
│   └── ingest.py              # builds the FAISS indices
├── src/
│   ├── llm.py                 # Ollama chat + embeddings wrapper
│   ├── context_manager.py     # stage 1
│   ├── planner.py             # stage 2
│   ├── retrieval.py           # FAISS similarity search per domain
│   ├── fusion_engine.py       # stage 3
│   ├── router.py              # stage 4 (routing decision)
│   ├── agents.py              # stage 4 (HR/IT/Finance RAG agents)
│   ├── evaluator.py           # stage 5
│   ├── human_loop.py          # stage 6
│   ├── pipeline.py            # wires stages 1-7 together (stage 7 = its return value)
│   ├── ingestion/
│   │   ├── loader.py          # PDF loading + chunking
│   │   └── build_index.py     # per-domain FAISS index builder
│   └── stores/                # Conversation / Policy / Evaluation / Feedback stores
├── data/
│   ├── vector_store/<domain>/ # FAISS indices (gitignored contents)
│   └── runtime/                # conversations.json, policy_store.json, *.jsonl logs
└── tests/
    └── test_pipeline.py
```

## How a query flows through the system

1. **Context Manager** loads the session's recent turns and derives a `focus_domain` hint.
2. **Planner** classifies intent (hr/finance/it/multi_domain/general) via keyword
   heuristics, falling back to the local LLM; multi-domain queries get split into
   per-domain sub-queries.
3. For each sub-query, the **Fusion Engine** retrieves top candidates from *all three*
   FAISS indices and scores each domain on 6 signals (semantic relevance, context
   relevance, historical success, retrieval confidence, latency, previous failures),
   combined via the Policy Store's weights.
4. The **Router** picks a domain (trusting the planner's hint when it has one, else the
   top fused score) and flags low-confidence routes.
5. The matching **domain agent** (HR/IT/Finance) answers strictly from its retrieved
   chunks, citing chunk numbers.
6. The **RAG Evaluation Layer** scores the answer on 6 axes and logs it to the
   Evaluation Store.
7. **Human-in-the-Loop**: answers below the score threshold (or with safety flags) are
   sent to an interactive CLI reviewer; every outcome is logged to the Feedback Store
   and nudges the Policy Store's per-domain stats (continuous learning).
8. The final answer is returned and the turn is recorded back into the Context Manager.
