# Phase 4 — Production AI Engineering & Tool Integration

A standalone project for Phase 4 of the 90-Day AI-Native Engineering Roadmap.

## Requirements source

The source of truth is “Phase 4 | Days 46–60: Production AI Engineering and Tool Integration” in the user-provided roadmap document.

## Scope

- MCP fundamentals and tool/resource integration
- External REST APIs, database, and document tools
- Authentication, authorization, RBAC, and scoped permissions
- Human approval before sensitive or consequential actions
- Async/background jobs, rate limits, retries, and caching
- Latency, token usage, and cost optimization
- Secure user access and document upload
- Tool timeouts and audit logging

## Isolation and operating constraints

- Keep this project self-contained.
- Do not copy, import, or reuse source code, data, or model artifacts from Phases 1–3.
- Use free/local tools; do not depend on paid APIs or models.
- Make changes manually, one file at a time, with each file path and edit location stated first.

## Expected deliverable

An authenticated application with secure tool execution, an audit trail, and failure-handling tests.

## Environment baseline

- Docker Desktop Linux engine verified with the `hello-world` container.
- Python 3.13.16 and Node.js 26.13.1 are available.
- WSL 2 is enabled.
- Local Ollama models are already available; do not repeat model setup checks.

## Implementation status

Phase 4 implementation is complete. Automated verification passed:
- Ruff checks and formatting: passed (36 files formatted).
- Test suite: 63 passed.
- `compileall`: passed.
- Alembic migration graph has one head: `f62a81b4c039`.

Completed:
- Authenticated HTTP and MCP access, active-user validation, RBAC, and scoped document access.
- Secure document upload/download, deletion approval, and audit logging.
- Crossref integration with timeouts, retries, Redis rate limiting, and caching.
- Authenticated ARQ research jobs with owner-scoped status access.
- Local Ollama summarization, token/latency reporting, and fallback that preserves Crossref results when summarization is unavailable.

Local LLM limitation:
- The configured model is `qwen3.5:2b-q4_K_M`. The live authenticated job returned five Crossref records, but Ollama did not complete summarization within two 30-second attempts; the response reported `Local summary unavailable.` and token counts were unavailable.
- The model receives bibliographic metadata only—not abstracts or full text. Treat any generated summary as assistive and verify claims against the linked papers.