# AI-Native Engineering

This repository documents my journey into AI-native engineering through hands-on projects and practical experimentation.

My focus is on understanding how modern AI systems are designed, built, tested, and prepared for real-world use. Rather than focusing only on theory, I aim to build working applications and document the engineering decisions behind them.

## Current Focus

**Phase 1 — Agentic AI & Multi-Agent Architecture**
<badge color="success">Completed</badge>

### Multi-Agent Research Assistant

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

## Roadmap

This repository follows a structured 90-day learning and building plan:

1. Agentic AI & Multi-Agent Architecture
2. Advanced RAG / Biomedical RAG
3. Multi-Agent RAG
4. Production AI Engineering & Tool Integration
5. Evaluation, Reliability & Observability
6. Deployment, Portfolio & Job Readiness

Each phase is intended to produce practical software, tests, documentation, and a clear Git history.

## Development Approach

I prefer building with tools that I can understand, test, and run locally whenever possible. For local AI development, I use Ollama and lightweight models, while keeping the architecture open to future integrations.

This repository will grow as I complete each phase of the roadmap.

---

*Built through continuous learning, experimentation, and hands-on engineering.*