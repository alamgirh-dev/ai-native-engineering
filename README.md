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

## Roadmap

This repository follows a structured 90-day AI-Native Engineering roadmap:

| Phase | Focus | Status |
|---|---|---|
| 1 | Agentic AI & Multi-Agent Architecture | Completed |
| 2 | Advanced RAG / Biomedical RAG | Completed |
| 3 | Multi-Agent RAG | Planned |
| 4 | Production AI Engineering & Tool Integration | Planned |
| 5 | Evaluation, Reliability & Observability | Planned |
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
