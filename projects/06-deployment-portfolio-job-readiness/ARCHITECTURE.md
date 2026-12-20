# Architecture — Production-Ready Multi-Agent RAG Platform

**Phase:** 6 — Deployment, Portfolio & Job Readiness
**Roadmap Duration:** Days 76–90
**Project:** 06-deployment-portfolio-job-readiness
**Architecture Status:** Updated Initial Design — Pending Implementation Verification
**Deployment Target:** Independent Local Docker Deployment

---

## 1. Architecture Overview

Phase 6 is an independently developed Multi-Agent RAG Platform designed for local deployment, automated verification, operational documentation, and portfolio presentation.

The application will be implemented as a completely standalone project with its own:

- Frontend application
- Backend API services
- Multi-agent orchestration
- Retrieval and RAG pipeline
- Database and vector storage
- Authentication and authorization
- Tool integration
- Evaluation and observability
- Environment configuration
- Docker and Docker Compose deployment
- Automated tests and CI/CD configuration
- Operational and portfolio documentation

### Primary Technology Decisions

| Layer | Technology |
|---|---|
| Frontend | Next.js / TypeScript |
| Backend | Python / FastAPI |
| Agent framework | LangGraph |
| LLM runtime | Local Ollama |
| Database | PostgreSQL |
| Vector storage | pgvector |
| Retrieval | BM25, dense vector search, hybrid retrieval and reranking |
| Evaluation | Ragas, DeepEval and custom evaluation |
| Observability | OpenTelemetry and structured logging |
| Deployment | Docker Desktop / Docker Compose |
| Containers | Linux containers |

All selected tools and services must comply with the free/local-only requirement.

No paid API, paid hosting, paid cloud infrastructure, or subscription-based deployment service will be introduced.

This architecture describes the intended system design. It does not represent an already implemented or verified application.

---

## 2. Project Isolation

Phase 6 is a completely independent standalone project.

All implementation and configuration will belong to:

`projects/06-deployment-portfolio-job-readiness/`

The project will maintain its own:

- Application source code
- Frontend implementation
- Backend services
- Agent orchestration
- Retrieval pipeline
- Database configuration
- Database schema and migrations
- Environment configuration
- Dockerfile and Docker Compose configuration
- Container network and persistent volumes
- Automated testing
- CI/CD configuration
- API documentation
- Architecture documentation
- Operational instructions
- Evaluation reports
- Portfolio deliverables

### Isolation Restrictions

No source code, modules, datasets, database schemas, migrations, containers, services, configuration, Docker setup, or architecture implementation from Phase 1–5 will be reused.

All required functionality must be independently implemented.

Existing project directories and their running services must remain untouched.

Phase 6 will not depend on any previous project's runtime resources.

---

## 3. Multi-Agent Application Architecture

### 3.1 Agent Orchestration

**Technology:** LangGraph

LangGraph is the primary agent framework.

The platform will independently implement its agent orchestration and workflow management.

The overall Roadmap defines the following agent responsibilities.

**Research and Multi-Agent Research capabilities:**

- Research Agent — information collection.
- Analysis Agent — information analysis.
- Verification Agent — unsupported claim and evidence verification.
- Report Agent — structured report generation.

**Multi-Agent RAG capabilities:**

- Query Planning Agent — question decomposition and planning.
- Retrieval Agent — relevant evidence retrieval.
- Evidence Analysis Agent — retrieved evidence analysis.
- Fact-checking/Validation Agent — source support and contradiction verification.
- Summarization Agent — structured evidence-based output.

These are Roadmap-defined responsibilities, not a claim that the Phase 6 graph has already been implemented.

The exact Phase 6 graph topology, node contracts, state design, and execution arrangement will be established during application design.

### 3.2 Agent Workflow Requirements

The independently developed workflow must address:

- Agent collaboration and responsibility boundaries.
- Task delegation.
- Shared state.
- Agent handoff.
- Workflow checkpoints.
- Sequential and parallel execution considerations.
- Tool calling.
- Retry and error handling.
- Failure recovery.
- Workflow traceability.
- Evidence verification.

The implementation must be evaluated using representative agent tasks.

---

## 4. Backend API Architecture

**Technology:** Python / FastAPI

The backend will independently provide:

- API endpoints.
- Application request handling.
- Agent workflow invocation.
- Retrieval and response coordination.
- Authentication and authorization.
- Tool integration.
- Document-related application operations.
- Human approval handling for sensitive actions.
- API documentation.

The backend will act as the application boundary between the frontend and the agent/RAG processing components.

Exact route definitions and request/response contracts will be finalized during implementation design.

---

## 5. Frontend Architecture

**Technology:** Next.js / TypeScript

Frontend responsibilities:

- User-facing application interface.
- Communication with the independent backend API.
- User authentication interface.
- Document-related application interactions.
- Submission of research questions.
- Display of agent-generated responses.
- Display of available evidence and citations.
- Presentation of relevant workflow results.

The frontend will be independently developed and integrated with the Phase 6 backend.

---

## 6. RAG and Retrieval Architecture

The project will implement its own independent retrieval pipeline.

### 6.1 Document Processing

Roadmap-aligned capabilities:

- Document ingestion.
- Document parsing.
- Document cleaning.
- Metadata handling.
- Chunking strategy.
- Embedding generation.

### 6.2 Retrieval

The retrieval pipeline will address:

- BM25 retrieval.
- Dense vector retrieval.
- Hybrid retrieval.
- Metadata filtering.
- Query rewriting and expansion.
- Reranking.
- Context selection.

### 6.3 Evidence-Grounded Response

The application will support:

- Citation-grounded responses.
- Source attribution.
- Evidence-based answer generation.
- Insufficient-evidence handling.
- Abstention when available evidence is insufficient.
- Unsupported-claim verification.
- Evidence limitations and uncertainty.

Retrieval quality and answer quality will be evaluated independently.

No existing retrieval implementation or indexing configuration from previous projects will be reused.

---

## 7. Local LLM and Embedding Architecture

**Technology:** Ollama

All model inference will use locally available models.

### 7.1 Selected Generation Model

**Model:** `granite3.3:2b`

Purpose:
- Local text generation.
- Multi-agent research tasks.
- Query planning.
- Evidence analysis.
- Structured summarization.

Selection basis: Project owner's previously verified satisfactory model experience.

Runtime verification: Successful.

### 7.2 Selected Text Embedding Model

**Model:** `nomic-embed-text:v1.5`

Purpose:
- Biomedical document text embeddings.
- Research query embeddings.
- Vector retrieval representation.

Embedding dimensions: 768.

Runtime verification: Successful through the local Ollama embedding API.

Backend embedding client: Implemented and verified.

### 7.3 Model Usage Policy

- Granite is used for text generation.
- Nomic is used for text embeddings.
- Both models execute locally through Ollama.
- Generation and embedding responsibilities remain separate.
- No paid or externally hosted LLM API is permitted.
- No unnecessary model downloads or duplicate models will be introduced.

Database vector schema, indexing and retrieval integration remain separate implementation tasks.

---

## 8. Database and Vector Storage Architecture

**Technology:** PostgreSQL / pgvector

The platform will maintain its own independent database configuration.

Database responsibilities include:

- Application data storage.
- RAG-related metadata storage.
- Vector storage.
- Retrieval-related data access.
- Independent database schema and migrations.

The database will have its own:

- Configuration.
- Credentials.
- Persistent storage.
- Container configuration.
- Application connectivity.

No existing Phase 1–5 database, schema, migration, volume, or database container will be reused.

Database and indexing decisions will be evaluated through actual implementation and available performance measurements.

---

## 9. Tool Integration Architecture

The overall Roadmap defines MCP, REST APIs, database tools, and document tools as relevant integration capabilities.

The Phase 6 platform will independently implement the applicable tool integration boundaries.

Responsibilities include:

- MCP fundamentals and tool integration.
- Approved REST API integration.
- Database tool integration.
- Document tool integration.
- Tool execution through defined agent workflows.

Specific integration targets and configuration must be established before implementation.

No paid service or unauthorized external dependency will be introduced.

### 9.1 Secure Tool Execution

Tool execution must respect:

- Authentication.
- Authorization.
- RBAC.
- Scoped permissions.
- Sensitive action restrictions.
- Human approval requirements.
- Audit trail requirements.

Tools must not execute sensitive or consequential actions without the required approval.

---

## 10. Authentication, Authorization and Human Oversight

The overall Roadmap includes authentication and production-oriented secure tool execution.

The Phase 6 independent application must address:

### Authentication

Secure user access to the application.

### Authorization

Access control according to the application's permission requirements.

### RBAC and Scoped Permissions

Role-based access control and restricted tool/data permissions.

### Human-in-the-Loop

Human approval before sensitive or consequential operations.

### Secure Execution

The application must address:

- Sensitive action gating.
- Permission-boundary enforcement.
- Audit logging.
- Secure tool execution.
- Access restriction.

The exact implementation contracts and authentication configuration will be finalized during application design.

---

## 11. Reliability and Failure Handling

The platform must address the reliability-related capabilities defined by the Roadmap.

These include:

- Error handling.
- Retries.
- Tool timeouts.
- Rate limits.
- Caching.
- Async/background job considerations.
- Failure recovery.
- Workflow reliability.
- Audit logging.

The application must verify relevant failure scenarios through automated tests.

Service reliability and scalability decisions must be documented with actual implementation evidence.

No unverified reliability or scalability claims will be made.

---

## 12. Logical Application Flow

The following diagram represents the intended logical application boundaries.

```text
             Next.js / TypeScript
                       |
                       v
                 FastAPI Backend
                       |
          +------------+-------------+
          |                          |
          v                          v
    Authentication              API Handling
    Authorization                    |
          |                          |
          +------------+-------------+
                       |
                       v
              LangGraph Orchestration
                       |
          +------------+-------------+
          |                          |
          v                          v
    Multi-Agent Workflow       Tool Integration
          |                    MCP / REST / DB
          |                    / Document Tools
          v                          |
    Independent RAG                  |
       Pipeline                      |
          |                          |
     +----+---------+----------------+
     |              |
     v              v
PostgreSQL       Ollama
 pgvector       Local Models
     |              |
     +------+-------+
            |
            v
     Evidence and Response
            |
            v
      Verification and
      Approval Boundaries
            |
            v
     Application Response
            |
            v
      Frontend Display
```

This is an intended logical architecture, not a verified runtime implementation or finalized agent graph.

---

## 13. Security and Biomedical Responsible Use

The platform will follow the biomedical and responsible-use boundaries defined by the Roadmap.

### Data Sources

Permitted biomedical knowledge sources may include:

- Public PubMed abstracts.
- Open-access papers.
- Authorized biomedical documents.

Controlled-access datasets must follow their applicable access, training, and data-use requirements.

Unauthorized real patient data must not be used.

Synthetic or authorized/de-identified data may be used where applicable.

### Response Requirements

Biomedical responses must address:

- Source citations.
- Evidence attribution.
- Uncertainty.
- Evidence limitations.
- Unsupported-claim prevention.

### Clinical Safety

The application must not be presented as a clinical diagnosis system or a replacement for medical professionals.

Clinical decisions or patient-care actions must not be executed automatically.

Qualified human review is required for high-impact workflows.

### Application Security Testing

The security verification scope includes:

- Prompt injection testing.
- Data leakage testing.
- Permission-boundary testing.
- Authentication and authorization verification.
- Sensitive action approval verification.

Security notes will reflect actual implementation and test evidence.

---

## 14. Evaluation and Observability Architecture

The project will independently implement its evaluation and observability responsibilities.

### 14.1 RAG Evaluation

Evaluation will consider:

- Retrieval relevance.
- Context precision.
- Context recall.
- Faithfulness.
- Unsupported answers.
- Citation correctness.

### 14.2 Agent Evaluation

Evaluation will consider:

- Agent task success.
- Tool-call accuracy.
- Workflow completion.
- Failure handling.
- Verification results.

### 14.3 Evaluation Tooling

Roadmap-aligned evaluation options:

- Ragas.
- DeepEval.
- Custom evaluation.
- Task-specific evaluation datasets.

The selected tools and execution configuration must comply with the free/local-only policy.

### 14.4 Observability

The architecture includes:

- Structured logging.
- OpenTelemetry tracing.
- Workflow inspection.
- Application execution evidence.
- Reliability measurements.

### 14.5 Evaluation Evidence

Representative evaluation cases will be used to inspect:

- Retrieval results.
- Generated answers.
- Citations.
- Tool calls.
- Quality metrics.
- Latency.
- Token usage.
- Cost where applicable.
- Failure metrics.

Regression tests will evaluate the effect of prompt and model changes.

Only actually measured results will be included in reports.

---

## 15. Local Deployment Architecture

**Platform:** Docker Desktop with Linux containers.

Deployment will use an independent Docker Compose project.

The deployment configuration will be developed entirely inside the Phase 6 project.

### Deployment Responsibilities

- Independent frontend containerization.
- Independent backend containerization.
- Independent database container.
- Application environment configuration.
- Service connectivity.
- Independent persistent storage.
- Container startup verification.
- Service health verification.
- Application runtime verification.

### Ollama Connectivity

Ollama connectivity from the containerized application must be verified before accepting its final runtime configuration.

### Isolation

Phase 6 will have its own:

- Compose project.
- Service configuration.
- Container configuration.
- Network configuration.
- Persistent volumes.
- Environment configuration.

No Phase 1–5 container or volume will be attached to the Phase 6 deployment.

### Cloud Deployment Boundary

The Roadmap identifies cloud deployment as a learning topic.

However, the project is restricted to free/local deployment.

Therefore:

- Docker Desktop local deployment is the approved deployment target.
- No paid cloud infrastructure will be used.
- No paid VPS or hosting service will be used.
- Local deployment will not be represented as public cloud deployment.
- The absence of public cloud hosting will be documented explicitly.

---

## 16. CI/CD Architecture

The project requires an independently configured CI/CD pipeline.

Expected responsibilities:

- Automated test execution.
- Code quality checks.
- Formatting checks.
- Python compilation checks.
- Application build verification.
- Deployment configuration verification.

The CI/CD provider and exact pipeline configuration have not yet been finalized.

They must be selected according to the authorized Roadmap scope and free-tool restriction.

No paid CI/CD service will be introduced.

Actual pipeline execution and verification evidence will be required before claiming CI/CD completion.

---

## 17. Database, Scalability and Reliability Trade-offs

The project will document its actual database, indexing, scalability, and reliability decisions.

This documentation will address:

- Database configuration.
- Vector storage.
- Retrieval and indexing considerations.
- Service boundaries.
- Local resource limitations.
- Failure-handling decisions.
- Scalability considerations.
- Reliability trade-offs.

All conclusions must be supported by actual implementation or available measurements.

No unverified performance or scalability claims will be made.

---

## 18. Production Configuration Considerations

The platform will document and verify:

- Environment configuration.
- Database configuration.
- Service configuration.
- Model runtime configuration.
- Container configuration.
- Application connectivity.
- Security requirements.
- Tool execution boundaries.
- Reliability considerations.
- Deployment configuration.
- Operational procedures.

Production readiness will be assessed through actual behavior, tests, deployment evidence, and documented limitations.

The architecture document itself does not establish production readiness.

---

## 19. Documentation and Portfolio Deliverables

The final project documentation and portfolio materials will include:

- Independent GitHub repository/project directory.
- Clean project README.
- Architecture documentation.
- Architecture diagram.
- Docker and deployment documentation.
- Environment configuration guidance.
- API documentation.
- Operational runbook.
- Automated testing documentation.
- Test and evaluation report.
- Security notes.
- Short demonstration video.
- Technical case study.
- System design discussion materials.
- Technical interview presentation pack.

All deliverables must describe the independently implemented Phase 6 application.

No planned functionality will be presented as completed functionality without verification.

---

## 20. Deployment and Architecture Limitations

The following details are not yet finalized by the current application design:

- Exact Phase 6 agent graph topology.
- Agent state and node contracts.
- Exact API route definitions.
- Exact application entities and database schema.
- Database indexing implementation details.
- Specific MCP and REST integration targets.
- Exact authentication and permission implementation contracts.
- Exact CI/CD provider.
- Exact deployment ports.
- Final container resource allocation.
- Final generation and embedding model selection.

These decisions must be finalized through individual design tasks and acceptance criteria.

The overall Roadmap defines the relevant capabilities and responsibilities, but does not prescribe every Phase 6 implementation detail.

No unsupported technology, architecture, or feature will be introduced to fill these gaps.

---

## 21. Implementation Status

| Component | Status |
|---|---|
| Independent project initialization | Completed |
| Project README | Created |
| Initial architecture documentation | Created |
| Updated architecture documentation | Pending verification |
| Frontend | Not started |
| Backend API | Not started |
| Multi-Agent orchestration | Not started |
| RAG and retrieval pipeline | Not started |
| Database configuration | Not started |
| Authentication and authorization | Not started |
| Tool integration | Not started |
| Security implementation | Not started |
| Evaluation implementation | Not started |
| Observability implementation | Not started |
| Docker configuration | Not started |
| CI/CD | Not started |
| Local deployment | Not started |
| API documentation | Not started |
| Operational runbook | Not started |
| Test and evaluation report | Not started |
| Demo video | Not started |
| Technical case study | Not started |
| Interview presentation pack | Not started |

---

## 22. Architecture Acceptance Principles

The architecture will be considered ready to guide implementation when:

1. Its capabilities are aligned with the authorized Roadmap.
2. The project remains completely independent.
3. All technology choices comply with the free/local-only restriction.
4. Agent responsibilities and application boundaries are documented.
5. Retrieval and evidence-grounding responsibilities are documented.
6. Tool integration and security boundaries are documented.
7. Human approval requirements are represented.
8. Evaluation and observability responsibilities are documented.
9. Biomedical responsible-use limitations are clear.
10. Local deployment and cloud limitations are explicit.
11. Planned and implemented capabilities are clearly distinguished.

This architecture is an independently designed target for Phase 6.

Production readiness will only be claimed after implementation, automated testing, deployment verification, evaluation, documentation, and final acceptance review.

---

**Independent Multi-Agent RAG Platform — Local Deployment, Evidence-Based Verification, Reliability and Portfolio Readiness.**