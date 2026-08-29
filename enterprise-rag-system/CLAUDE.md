# CLAUDE.md — working context for this project

This file orients any Claude session working in `enterprise-rag-system/`. Read it before
making structural changes.

## What this is

An implementation of a multi-agent enterprise RAG system, built for Review-1 of a
research paper. The target architecture was specified as a system diagram (not yet
saved as a file in this repo — its content is transcribed into
[`docs/architecture.md`](docs/architecture.md)). Treat that doc as the source of truth
for component names and data flow; do not rename pipeline stages without checking it.

## Input data

Three PDFs live in `../input_files/` (sibling to this project folder, not inside it —
don't move them):

- `HR.pdf` — GovS 003: People (UK gov functional standard, v2.1, 2025-05-15)
- `Finance.pdf` — GovS 006: Finance (UK gov functional standard, v3.1, 2024-07-31)
- `IT_reduced.pdf` — NIST SP 800-53A Rev. 5 (security/privacy control assessment)

These are the three domain corpora behind the HR / IT / Finance RAG agents in the
architecture's Adaptive Routing stage. They are real government/standards documents,
not synthetic test data — chunking and retrieval strategy should account for their
structure (numbered clauses, control IDs like `AC-01`, cross-references, glossaries).

`pdftotext -layout` (poppler, already on PATH via mingw64) works for text extraction in
this environment; the sandboxed PDF-page-image renderer (`pdftoppm`) is NOT installed,
so don't rely on visual PDF rendering — extract text instead.

## Environment notes

- Windows machine, PowerShell primary shell, Bash tool (Git Bash/MSYS) also available.
- No git repository initialized yet in `Working_file/`.
- Python available at both a Windows Store shim and an Anaconda install
  (`/c/Users/yashw/anaconda3/python`) — prefer the Anaconda one for anything needing
  real packages (numpy/pandas/embedding libs etc.), since the Store shim is bare.
- No RAG/LLM framework, vector DB, or embedding library confirmed installed yet —
  verify before assuming LangChain/LlamaIndex/FAISS/Chroma/etc. are available.

## Decisions made (confirmed with the user 2026-08-29)

- **LLM**: local Ollama, not a paid API — user explicitly asked for a free/local stack.
  `llama3.2:latest` (3.2B, already pulled) for chat, `nomic-embed-text` for embeddings.
  Both accessed through `langchain-ollama` wrappers in `src/llm.py`. If swapping models,
  change `OLLAMA_CHAT_MODEL`/`OLLAMA_EMBED_MODEL` in `config.py` — don't hardcode model
  names elsewhere.
- **Vector store**: FAISS, local, one index per domain under `data/vector_store/<domain>/`.
  Built by `scripts/ingest.py` — rerun it if `input_files/*.pdf` changes; the indices are
  gitignored so they must be rebuilt on a fresh checkout.
- **Orchestration**: plain Python, no LangGraph/agent framework — chosen for an easier
  paper writeup (control flow is fully explicit in `src/pipeline.py`) and to keep the
  dependency surface small given everything else is already local/free.
- **Scope**: "full pipeline, simplified" — all 7 stages are implemented, but the
  model-shaped parts are heuristics/weighted-sums rather than trained models:
  - Fusion Scoring Model → weighted sum (`src/fusion_engine.py`), weights live in the
    Policy Store, nudged by an EMA on feedback (not a learned model).
  - RAG Evaluation Layer → mostly heuristics + one LLM-judge call for faithfulness
    (`src/evaluator.py`) — not a calibrated eval framework (e.g. RAGAS).
  - Human-in-the-Loop reviewer interface → interactive CLI prompt in `main.py`/
    `src/human_loop.py`, not a real web portal.
  - Continuous learning → `PolicyStore.apply_feedback` EMA-nudges per-domain
    historical-success/failure-rate stats; there is no retraining step.
  If a later paper revision needs any of these upgraded to something more rigorous
  (e.g. a real learned router, RAGAS-based eval, a Streamlit reviewer UI), that's a
  scope change to discuss with the user first, not something to swap in unilaterally.

## Requester-identity disambiguation (added 2026-08-29)

The user identified a real gap by testing with a hypothetical ("Santosh from Sales asks
'raise PR', Ashok from software asks 'raise PR' — does it route differently?"). Verified
empirically that the answer was no: `ConversationStore.user_profile` existed as a field
but was never populated or read anywhere. Then found a *real* (non-hypothetical)
instance of the same problem in the actual corpora: the word "risk" is meaningfully
present in all three documents but means workforce risk (HR), risk appetite/audit (
Finance), and security/privacy risk assessment (IT/NIST) — confirmed via `grep` on the
extracted text, not assumed.

Fix implemented: a `role_affinity` 7th Fusion Engine signal (`src/fusion_engine.py`)
driven by `docs/role_domain_mapping.csv` (loaded via `src/role_mapping.py`, cached
module-level — if the CSV changes at runtime, the process needs restarting since
`_cache` isn't invalidated). A role is supplied via `main.py --role <role>`, threaded
through `Pipeline.handle_query(session_id, query, role=...)` into `ContextState.role`,
and persisted to the session's `user_profile` in the Conversation Store.

The actual disambiguation override lives in `apply_role_disambiguation()` in
`src/pipeline.py`, deliberately kept as a standalone pure function (not inlined in
`handle_query`) so it's unit-testable without a live Ollama instance — see
`tests/test_pipeline.py::TestRoleDisambiguation`. It only fires when
`plan_result.intent == "multi_domain"` (the Planner already couldn't resolve it) *and*
the role maps to a concrete domain; single-domain-classified queries and unmapped roles
(e.g. `sales`, deliberately left blank in the CSV since none of the three corpora cover
sales) are untouched and fall through to the pre-existing fan-out-to-all-domains
behavior. Don't remove that fallback — it's the deliberate answer to "what happens when
even role doesn't resolve it," not a bug.

If the role roster or domain set grows, edit `docs/role_domain_mapping.csv` — don't
hardcode role→domain logic elsewhere. `PolicyStore` guard-fills any new fusion-weight
keys added to `config.DEFAULT_FUSION_WEIGHTS` for old `policy_store.json` files, so
adding more signals later won't break existing runtime state.

## Environment gotchas hit while building this

- The shared Anaconda base env (`anaconda3/python`) already has `langchain`/`ollama`
  packages but not `faiss-cpu`/`langchain-community`/`pypdf`, and installing into it
  surfaced pre-existing dependency conflicts (protobuf vs. tensorflow/streamlit/airflow)
  unrelated to this project. **This project now uses its own venv at
  `enterprise-rag-system/.venv/`** — always use that interpreter
  (`.venv/Scripts/python`), not the Anaconda one, for this project.
- `FAISS.load_local` requires `allow_dangerous_deserialization=True` in the installed
  langchain-community version — already set in `src/retrieval.py`; don't remove it or
  index loading breaks.
- `langchain_community.vectorstores.FAISS` emits a deprecation warning (community
  package being sunset in favor of a standalone `langchain-faiss` package). Harmless for
  now; revisit if it's actually removed in a future langchain-community release.

## Conventions

- Keep `README.md` user-facing (what/why/how to run); keep this file (`CLAUDE.md`)
  implementation/context-facing (decisions, gotchas, environment quirks).
- Update the "Project status" section of `README.md` as stages get implemented — don't
  let it drift from what's actually built.
