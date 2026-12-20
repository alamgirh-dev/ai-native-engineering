# Phase 6 — Portfolio & Job Readiness Pack

## 1. Project Overview

**Project:** Production-Ready Multi-Agent RAG Platform

**Project Type:** Backend-only Multi-Agent RAG Application

**Deployment:** Local Docker Desktop Linux Containers

This project implements an independent backend platform for document ingestion, embedding generation, hybrid retrieval, evidence analysis, and evidence validation.

The project uses local Ollama models without model fine-tuning or paid model APIs.

The frontend is intentionally excluded from this project implementation.

## 2. Problem Statement

Research applications need a reliable way to organize documents, retrieve relevant evidence, analyze retrieved content, and identify unsupported claims.

A basic LLM response alone does not guarantee that generated statements are supported by available evidence.

This project addresses that problem through a backend pipeline combining document ingestion, vector-based retrieval, lexical retrieval, evidence analysis, and validation.

## 3. Implemented Technology Stack

| Component | Technology |
|---|---|
| Backend API | Python / FastAPI |
| Agent orchestration | LangGraph |
| LLM runtime | Local Ollama |
| Embedding model | nomic-embed-text:v1.5 |
| Database | PostgreSQL 16 |
| Vector extension | pgvector |
| Database driver | Psycopg 3 |
| Deployment | Docker / Docker Compose |
| Testing | Pytest |
| Code quality | Ruff |
| CI | GitHub Actions |

## 4. System Architecture

### Main Processing Flow

```text
                 Client
                   |
                   v
              FastAPI API
                   |
          Research Question
                   |
                   v
             Query Planner
                   |
                   v
           Hybrid Retrieval
             /         \
            /           \
       BM25 Search   Dense Vector Search
            \           /
             \         /
          Rank Fusion
                |
                v
        Retrieved Evidence
                |
                v
         Evidence Analysis
                |
                v
        Evidence Validation
                |
                v
          Final Response
```

### Document Ingestion Flow

```text
Text Document
     |
     v
Text Cleaning
     |
     v
Document Chunking
     |
     v
Ollama Embedding Generation
     |
     v
PostgreSQL + pgvector
```

### Agent Workflow

The LangGraph workflow currently implements:

1. Evidence Analysis.
2. Evidence Validation.
3. Shared workflow state.
4. Sequential agent handoff.

The query-planning and retrieval stages are integrated through the backend application flow.

## 5. Implemented API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Application health |
| POST | `/agents/query-plan` | Research question planning |
| POST | `/agents/evidence-analysis` | Evidence analysis |
| POST | `/agents/evidence-validation` | Evidence validation |
| POST | `/agents/evidence-workflow` | LangGraph evidence workflow |
| POST | `/documents/ingest` | Document ingestion |
| POST | `/retrieval/search` | Hybrid retrieval |
| POST | `/rag/query` | End-to-end RAG query |

## 6. Database and Retrieval Implementation

PostgreSQL stores document chunks and their associated metadata and embeddings.

The document storage implementation includes:

- Source identifier.
- Chunk index.
- Text content.
- JSON metadata.
- 768-dimensional embedding.
- Creation timestamp.

The retrieval implementation combines:

- BM25 lexical ranking.
- Dense vector retrieval through pgvector.
- Reciprocal Rank Fusion.

The implemented BM25 ranking currently runs in the application layer over stored chunks. Large-scale retrieval performance has not been benchmarked.

## 7. Testing and Verification Results

### Automated Testing

**Recorded full test execution:**

| Metric | Result |
|---|---|
| Total tests | 74 |
| Passed | 74 |
| Failed | 0 |
| Recorded duration | 4.82 seconds |

### Docker Verification

- Docker image build: Successful.
- PostgreSQL container: Healthy.
- API container: Healthy.
- pgvector extension: Active.
- API health endpoint: HTTP 200.
- Local API binding: `127.0.0.1:8001`.

### Live RAG Verification

The live smoke test verified:

1. Document ingestion.
2. Embedding generation.
3. PostgreSQL document storage.
4. Hybrid retrieval.
5. Query planning.
6. Evidence analysis.
7. Evidence validation.

The test document was successfully retrieved from PostgreSQL and subsequently deleted after verification.

### Important Evaluation Finding

One live sample exposed a semantic validation limitation: a statement directly present in the supplied evidence was classified as unsupported by the semantic validation stage, even though deterministic integrity checks returned PASS.

Therefore:

- Deterministic integrity PASS does not guarantee semantic correctness.
- Biomedical answer accuracy has not been established.
- More representative evaluation data is required before making accuracy claims.

## 8. Security and Deployment Boundary

This is a local-only backend deployment.

Security configuration includes:

- API bound to localhost.
- Database accessible through the internal Docker network.
- Persistent database volume.
- Environment-based configuration.
- `.env` excluded from Git.

The following are not claimed as implemented:

- API authentication.
- User authorization.
- Production secret management.
- Formal prompt-injection evaluation.
- External security assessment.
- Public cloud deployment.

The system is not a clinically validated application and must not autonomously execute patient-care decisions.

## 9. Technical Case Study

### Challenge

Build an independent RAG backend that can store document evidence, retrieve relevant content, and validate generated analysis against retrieved evidence.

### Implementation

The application integrates FastAPI, LangGraph, PostgreSQL, pgvector, local Ollama embeddings, BM25 retrieval, and Docker Compose.

The ingestion pipeline cleans and chunks text before generating embeddings and saving the resulting records.

The retrieval stage combines lexical and dense search rankings.

The evidence workflow passes generated analysis to a validation stage that performs semantic classification and deterministic integrity checks.

### Engineering Decisions

- Local Ollama avoids dependence on paid model APIs.
- PostgreSQL provides persistent document storage.
- pgvector supports embedding-based retrieval.
- Hybrid retrieval combines lexical and dense search.
- LangGraph manages the evidence analysis-validation handoff.
- Docker Compose provides a reproducible local deployment.

### Known Trade-offs

- BM25 currently processes stored chunks in the application layer.
- A dedicated vector index has not been configured.
- Retrieval scalability and concurrent workload performance have not been benchmarked.
- The current document ingestion API accepts text content rather than providing a complete file-format parsing pipeline.
- Semantic validation requires further evaluation.

### Outcome

The backend supports a tested local workflow from text ingestion through embedding storage, hybrid retrieval, analysis, and validation.

The implementation has passed its recorded 74-test suite and live local RAG smoke test.

## 10. Demo Video Script

**Suggested duration:** 4–5 minutes.

This is a recording script, not a claim that a demo video has already been recorded.

### Scene 1 — Project Introduction

Show the project repository and explain:

"This project implements a backend-only Multi-Agent RAG Platform using FastAPI, LangGraph, PostgreSQL, pgvector, and local Ollama models."

### Scene 2 — Deployment

Show:

```powershell
docker compose up -d
docker compose ps
```

Explain that the API and database run using Docker Compose.

### Scene 3 — API Health

Open:

`http://127.0.0.1:8001/docs`

Show the available API endpoints and health response.

### Scene 4 — Document Ingestion

Use `/documents/ingest` to submit a sample research text.

Explain text cleaning, chunking, embedding generation, and persistent storage.

Use synthetic demonstration text rather than real patient data.

### Scene 5 — Hybrid Retrieval

Use `/retrieval/search`.

Show the retrieved source, chunk content, metadata, and ranking score.

Explain that lexical and dense vector results are combined through Reciprocal Rank Fusion.

### Scene 6 — End-to-End RAG

Use `/rag/query`.

Show:

- Query plan.
- Retrieved evidence.
- Generated analysis.
- Validation report.

### Scene 7 — Testing and Limitations

Show the recorded test result:

`74 passed`

Explain the distinction between deterministic integrity checks and semantic validation accuracy.

Conclude by identifying the application as a local backend research platform, not a clinically validated production system.

## 11. Interview Presentation Outline

### Slide 1 — Project Introduction

Production-Ready Multi-Agent RAG Platform.

### Slide 2 — Problem

Evidence retrieval, unsupported claims, and research answer validation.

### Slide 3 — Architecture

FastAPI, LangGraph, Ollama, PostgreSQL, and pgvector.

### Slide 4 — Document Ingestion

Cleaning, chunking, embedding generation, and storage.

### Slide 5 — Retrieval

BM25, dense vector retrieval, and Reciprocal Rank Fusion.

### Slide 6 — Multi-Agent Workflow

Query planning, evidence analysis, and validation handoff.

### Slide 7 — Deployment

Docker Compose, local Ollama connectivity, PostgreSQL, and health checks.

### Slide 8 — Testing and Evaluation

74 passing tests and recorded live integration verification.

### Slide 9 — Limitations

Semantic validation errors, unbenchmarked scalability, incomplete authentication, and absence of a public deployment.

### Slide 10 — Engineering Lessons

- Separate retrieval quality from answer quality.
- Separate deterministic integrity checks from semantic judgment.
- Preserve evidence limitations.
- Verify application behavior through automated and live tests.
- Avoid claiming production readiness beyond measured results.

## 12. Interview Preparation Questions

### Q1. Why did you choose hybrid retrieval?

Because lexical and dense vector retrieval provide complementary ranking signals. The implementation combines both rankings using Reciprocal Rank Fusion.

### Q2. Why use pgvector?

It allows embeddings to be stored and queried alongside document records in PostgreSQL.

### Q3. Why use LangGraph?

It provides the workflow structure for shared state and sequential evidence-analysis and validation handoff.

### Q4. Does deterministic integrity PASS guarantee that an answer is correct?

No. Deterministic integrity checks and semantic claim validation measure different properties. A PASS does not establish semantic correctness.

### Q5. Is the platform production-secured?

No. It is a locally deployed backend. Authentication, authorization, production secrets, and external security verification remain incomplete.

### Q6. Did you fine-tune an LLM?

No. The application uses existing local Ollama models for generation and embedding. Model fine-tuning was not part of this implementation.

### Q7. What are the main scalability limitations?

BM25 currently processes the stored document collection in the application layer. Retrieval performance, concurrent workloads, and large-scale indexing have not been benchmarked.

### Q8. Is this a clinical decision-support system?

It is a research-support prototype. It is not clinically validated and does not replace qualified human review.

## 13. Portfolio Description

A backend-only Multi-Agent RAG platform built with FastAPI, LangGraph, PostgreSQL, pgvector, and local Ollama models. Implements document ingestion, embedding generation, BM25 and dense vector hybrid retrieval, evidence analysis, and validation. Containerized with Docker Compose and verified through automated tests and live local integration checks.

## 14. Project Completion Assessment

| Deliverable | Status |
|---|---|
| Backend API | Implemented |
| LangGraph evidence workflow | Implemented |
| Document ingestion | Implemented |
| Embedding generation | Implemented |
| PostgreSQL storage | Implemented |
| pgvector retrieval | Implemented |
| BM25 + dense hybrid retrieval | Implemented |
| End-to-end RAG API | Live verified |
| Automated test suite | 74 passed |
| Docker local deployment | Healthy |
| Architecture documentation | Existing |
| API documentation | Existing |
| Operational runbook | Existing |
| Evaluation report | Existing |
| Security notes | Created |
| Portfolio