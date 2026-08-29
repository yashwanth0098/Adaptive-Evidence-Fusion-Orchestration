# Architecture (transcribed from the design diagram)

Source: system architecture diagram provided by the user (image, not stored in this
repo as a file). Transcribed here so it can be versioned and referenced by code/docs.

## Pipeline stages

**User → 1 → 2 → 3 → 4 → 5 → 6 → 7 → Output**, with side stores/loops as noted.

### 1. Conversation Context Manager
- Conversation History Store (Session, Turns, Metadata)
- Context Aggregation (Previous turns, User profile, Session data)
- Context State Representation
- Bidirectional "Retrieve Contextual Information" link (blue, dashed = Data/Knowledge
  Flow) to **Data & Knowledge Sources**.

### 2. Planner / Intent Understanding
- Intent Detection (Classification)
- Entity Extraction
- Query Decomposition (if required)

### 3. Evidence Fusion Engine
Six scoring signals feed a **Fusion Scoring Model (Weighted / Learned)**:
- Semantic Relevance — Query ↔ Doc similarity
- Context Relevance — Conversation context match
- Historical Success — Tool/Source success rate
- Retrieval Confidence — Retriever score (similarity, rerank score)
- Latency — Expected response time
- Previous Failures — Recent failures, error patterns

Bidirectional link (purple, dashed = Metrics/Logs Flow) to **Observability &
Analytics** (Logging & Tracing, Performance Metrics, Failure Analysis, Drift Detection,
Dashboards & Alerts).

### 4. Adaptive Routing
- Routing Policy / Decision Engine (Multi-Objective Optimization)
- Routes to one or more of: **HR RAG/Agent**, **IT RAG/Agent**, **Finance RAG/Agent**
- Reads from/writes to **Policy Store** (Routing Policies, Weights, Constraints) —
  dashed red link (Feedback/Learning Flow), i.e. policy is updated from downstream
  feedback, not just read once.

### 5. RAG Evaluation Layer
Scores feed an **Overall RAG Score (Weighted)**:
- Answer Relevance
- Context Precision
- Faithfulness (Groundedness)
- Coherence
- Source Attribution
- Safety & Compliance

Bidirectional link (blue, dashed) to **Evaluation Store** (Scores, Feedback, Ground
Truth, Evaluation Logs).

### 6. Human-in-the-Loop
- Review & Validation
- Feedback / Correction
- Approval / Override

Connected to:
- **Reviewer Interface (UI / Portal)** — bidirectional dashed red link
- **Feedback Store** (Human Feedback, Corrections, Overrides) — bidirectional dashed
  red link

A long dashed red **"Feedback Loop (Continuous Learning)"** arrow runs from stage 6
back up to stage 1 (Conversation Context Manager), closing the loop.

### 7. Output
Final response returned to the user.

## Data & Knowledge Sources (right side)
- Enterprise Documents (HR, IT, Finance Policies) — this is `../../input_files/`:
  `HR.pdf`, `Finance.pdf`, `IT_reduced.pdf`
- Knowledge Base / Wiki
- FAQs & Standard Operating Procedures
- Vector Store (Embeddings Index)

Linked to stage 1 (context retrieval) and implicitly to stages 3–4 (the RAG
agents/evidence fusion retrieve from here too, per the architecture's intent even
though the diagram draws the explicit arrow at stage 1).

## Observability & Analytics (right side, mid)
Logging & Tracing · Performance Metrics · Failure Analysis · Drift Detection ·
Dashboards & Alerts — fed by stage 3.

## Side stores
- **Policy Store** — routing policies, weights, constraints (feeds stage 4)
- **Evaluation Store** — scores, feedback, ground truth, evaluation logs (fed by
  stage 5)
- **Reviewer Interface** and **Feedback Store** — human feedback, corrections,
  overrides (stage 6)

## Cross-cutting infrastructure (bottom band)
Authentication & Authorization · Monitoring & Alerting · API Gateway · Cache Layer
(Redis) · Config & Secrets Management — underpin all stages, not sequenced.

## Legend
- Black solid — Primary Flow
- Blue dashed — Data / Knowledge Flow
- Purple dashed — Metrics / Logs Flow
- Red dashed — Feedback / Learning Flow

## Mapping to this project's data

| Diagram concept | Concrete artifact |
|---|---|
| Enterprise Documents (HR, IT, Finance Policies) | `input_files/HR.pdf` (GovS 003: People), `input_files/Finance.pdf` (GovS 006: Finance), `input_files/IT_reduced.pdf` (NIST SP 800-53A Rev. 5) |
| HR RAG/Agent | Domain agent over `HR.pdf` corpus |
| IT RAG/Agent | Domain agent over `IT_reduced.pdf` corpus |
| Finance RAG/Agent | Domain agent over `Finance.pdf` corpus |
| Vector Store (Embeddings Index) | Not yet chosen — see open decisions in `../CLAUDE.md` |
