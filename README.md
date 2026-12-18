# AI-Native Engineering

This repository documents my journey into AI-native engineering through hands-on projects, practical experimentation, and applied AI system development.

My focus is on understanding how modern AI systems are designed, built, tested, evaluated, and prepared for real-world use. Rather than focusing only on theory, I build working applications and document the engineering decisions behind them.

## Completed Projects

### Phase 1 — Agentic AI & Multi-Agent Architecture

**Status:** Completed

#### Multi-Agent Research Assistant

My first project is a research assistant built with LangGraph. It uses multiple specialized agents to collect information, analyze evidence, verify findings, and generate structured research reports.

**Tech Stack**

- Python
- LangGraph
- FastAPI
- Ollama
- Qwen3 (1.7B)
- Tavily Search API
- Pydantic
- Pytest
- Ruff

**Key Features**

- Parallel research task execution
- Evidence collection and validation
- Evidence-grounded analysis
- Verification of research findings
- Follow-up research when evidence is insufficient
- Structured report generation
- API-based access through FastAPI

**Project Resources**

- [Source Code & Setup Instructions](projects/01-multi-agent-research-assistant/README.md)
- [System Architecture](projects/01-multi-agent-research-assistant/docs/ARCHITECTURE.md)

**Testing:** 52 automated tests passed.

---

### Phase 2 — Advanced RAG / Biomedical RAG

**Status:** Completed

#### Biomedical Knowledge RAG

A biomedical retrieval-augmented generation system built around PubMed literature. The application ingests biomedical publications, retrieves relevant evidence using hybrid search and neural reranking, and generates evidence-grounded answers with PMID citation validation.

**Tech Stack**

- Python 3.13
- PubMed E-utilities
- Ollama
- Nomic Embed Text
- Qwen models
- llama.cpp
- BM25 and dense vector retrieval
- Pytest
- Ruff

**Key Features**

- PubMed article search and ingestion
- XML parsing, metadata extraction, and document processing
- Biomedical document chunking
- Embedding-based vector retrieval
- BM25 and dense hybrid retrieval
- Metadata-aware retrieval
- Biomedical query rewriting
- Neural reranking with a local Qwen reranker
- Evidence and context selection
- Citation-grounded answer generation
- PMID citation validation
- Insufficient-evidence handling
- Retrieval evaluation and answer-quality benchmarking

**Retrieval Evaluation**

The evaluation used 6 queries and 145 judged query-document pairs.

| Metric | Result |
|---|---:|
| Precision@5 | 0.4333 |
| Recall@5 | 0.6964 |
| MRR@20 | 1.0000 |
| nDCG@5 | 0.8049 |

*Recall@5 is calculated against the available relevance-judgment pool, not the entire PubMed corpus.*

**Project Resources**

- [Source Code & Setup Instructions](projects/02-biomedical-knowledge-rag/README.md)
- [API & CLI Reference](projects/02-biomedical-knowledge-rag/docs/api-reference.md)
- [Retrieval Evaluation Report](projects/02-biomedical-knowledge-rag/docs/retrieval-evaluation-report.md)

**Verification:** Automated tests and end-to-end demo completed.

---

### Phase 3 — Multi-Agent RAG / Biomedical Research Assistant

**Status:** Completed

#### Multi-Agent Biomedical Research Assistant

A LangGraph workflow that answers biomedical research questions using retrieved PubMed abstracts. Specialized agents handle query planning, retrieval, evidence analysis, validation, and summarization.

**Tech Stack**

- Python 3.13
- LangGraph
- FastAPI
- PubMed E-utilities
- Ollama with `qwen3.5:2b-q4_K_M`
- SQLite checkpoints
- Pytest
- Ruff

**Key Features**

- Parallel PubMed search and abstract retrieval
- Evidence analysis and claim validation
- Checkpointed runs that can resume after failure
- FastAPI `/health` and `/research` endpoints
- Run records with workflow traces

**Testing:** 67 automated tests passed; Ruff, formatting, and compile checks passed.

**Live Run:** Run `20261214_230404` completed all five agents and retrieved four abstracts in 1,830.89 seconds.

**Research limitation:** A completed run verifies end-to-end execution, not scientific accuracy. The generated synthesis and validator showed factual and comparison-group errors; verify claims against cited abstracts. This is not a clinical tool.

**Project Resources**

- [Source Code, Setup & Usage](projects/03-multi-agent-biomedical-research-assistant/README.md)
- [System Architecture](projects/03-multi-agent-biomedical-research-assistant/ARCHITECTURE.md)
- [Model Evaluation & Limitations](projects/03-multi-agent-biomedical-research-assistant/PHASE3_MODEL_EVALUATION_AND_LIMITATIONS.md)

---

### Phase 4 — Production AI Engineering & Tool Integration

**Status:** Completed

#### Production AI Engineering & Tool Integration

An authenticated research platform with scoped tool access, approval-gated document deletion, audited document operations, and background Crossref research jobs.

**Tech Stack**

- Python 3.13, FastAPI, PostgreSQL, SQLAlchemy, Alembic
- Redis and ARQ
- MCP
- Crossref REST API
- Local Ollama with `qwen3.5:2b-q4_K_M`
- Pytest and Ruff

**Key Features**

- JWT authentication, RBAC, and owner-scoped access
- Secure document upload/download and approval-gated deletion
- Audited MCP tools and Crossref searches
- Background research jobs, rate limits, retries, and caching
- Ollama summarization with token/latency reporting and fallback to raw results

**Verification:** 63 automated tests passed; Ruff, formatting, and `compileall` checks passed. Alembic migration graph has one head: `f62a81b4c039`.

**Local LLM limitation:** The live authenticated job returned five Crossref records, but Ollama did not complete summarization within two 30-second attempts. The fallback preserved the papers and reported `Local summary unavailable.` Token counts were unavailable. The model receives bibliographic metadata only—not abstracts or full text—so verify any summary against the linked papers.

**Project Resources**

- [Source Code & Setup Instructions](projects/04-production-ai-engineering-tool-integration/README.md)

---

### Phase 5 — Evaluation, Reliability & Observability

**Status:** Completed

#### AI Evaluation, Reliability & Observability

A standalone evaluation and observability project for measuring RAG answer quality, citation correctness, agent task execution, security scenarios, inference performance, and prompt/model regression.

The project also generates an integrated HTML dashboard from evaluation reports, structured logs, and trace records.

**Tech Stack**

- Python
- Ragas
- Ollama
- `granite3.3:2b`
- `nomic-embed-text:v1.5`
- OpenTelemetry
- Pytest
- Ruff

**Key Features**

- RAG and answer evaluation using Faithfulness, Answer Relevancy, Context Precision, and Context Recall
- Separate citation identifier correctness, precision, recall, and F1 measurements
- Agent evaluation covering task success, tool-call accuracy, and workflow completion
- Security evaluation covering prompt injection, data leakage, and permission boundaries
- Inference performance measurement, including latency, token usage, and failures
- Structured JSONL logging and local OpenTelemetry tracing
- Baseline and candidate prompt/model evaluation report comparison
- HTML Evaluation & Observability Dashboard with six independent sections

**Performance and Evaluation**

The evaluation workflow records generation and embedding request statistics, latency, token usage, and failures. Monetary inference cost remains `not_measured` because no local cost rate is configured.

**Verification:** 204 automated tests passed. Ruff checks, formatting verification, and Python compilation checks passed.

**Evaluation limitations:**

- Agent and security evaluations use synthetic recorded scenarios; they do not represent live production agent execution or penetration testing.
- Citation identifier matching does not independently establish semantic evidence support.
- Model-based evaluation scores do not prove scientific correctness.
- Prompt/model regression comparisons are descriptive because no automated pass/fail threshold is configured.
- Monetary inference cost remains unmeasured without a configured local rate.
- Evaluation scores may vary between model-based runs.

**Project Resources**

- [Source Code & Setup Instructions](projects/05-evaluation-reliability-observability/README.md)
- [System Architecture](projects/05-evaluation-reliability-observability/ARCHITECTURE.md)
- [Evaluation & Observability Dashboard](projects/05-evaluation-reliability-observability/reports/evaluation_dashboard.html)

---

## Roadmap

This repository follows a structured 90-day AI-Native Engineering roadmap:

| Phase | Focus | Status |
|---|---|---|
| 1 | Agentic AI & Multi-Agent Architecture | Completed |
| 2 | Advanced RAG / Biomedical RAG | Completed |
| 3 | Multi-Agent Biomedical Research Assistant | Completed |
| 4 | Production AI Engineering & Tool Integration | Completed |
| 5 | Evaluation, Reliability & Observability | Completed |
| 6 | Deployment, Portfolio & Job Readiness | Planned |

Each phase is intended to produce practical software, tests, documentation, evaluation evidence, and a clear Git history.

## Development Approach

I prefer building with tools that I can understand, test, and run locally whenever possible.

For local AI development, I use Ollama and lightweight models, while keeping the architecture open to future integrations.

I emphasize:

- Practical implementation over theory alone
- Modular and maintainable system design
- Evidence-grounded AI outputs
- Automated testing and evaluation
- Reliability, traceability, and reproducibility
- Clear technical documentation

This repository will continue to grow as I progress through the roadmap and build more production-oriented AI systems.

---

*Built through continuous learning, experimentation, and hands-on engineering.*