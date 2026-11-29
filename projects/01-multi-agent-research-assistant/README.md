
# Multi-Agent Research Assistant

An evidence-grounded AI research assistant built with Python, LangGraph, FastAPI, and Ollama.

The system accepts a research question, executes bounded research tasks, analyzes collected evidence, verifies findings, and generates a structured report with citations and limitations.

## Features

- Four-agent architecture:
  - Research Agent
  - Analysis Agent
  - Verification Agent
  - Report Agent
- LangGraph orchestration and shared state.
- Parallel research task execution.
- Tavily-powered web research.
- Evidence-grounded analysis and verification.
- Structured report generation.
- Deterministic report generation through the synthesizer node (not an LLM-powered agent).
- Pydantic data validation.
- Bounded follow-up research cycles.
- FastAPI REST API.
- Automated tests with pytest.
- Code quality checks with Ruff.
- Local LLM support through Ollama.

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.13 |
| Agent Framework | LangGraph |
| API Framework | FastAPI |
| Data Validation | Pydantic |
| Research Tool | Tavily |
| Local LLM | Ollama |
| Testing | pytest |
| Linting | Ruff |

## Project Structure

01-multi-agent-research-assistant/
|-- docs/
|   |-- ARCHITECTURE.md
|   `-- PROJECT_BRIEF.md
|-- src/
|   `-- research_assistant/
|       |-- agents/
|       |-- config/
|       |-- graph/
|       |-- llm/
|       |-- schemas/
|       |-- tools/
|       `-- api.py
|-- tests/
|-- pyproject.toml
`-- README.md

## Prerequisites

- Python 3.13
- Git
- Ollama
- Tavily API key

## Ollama Setup

Install Ollama from:

https://ollama.com/download

Download the local model:

```powershell
ollama pull qwen3:1.7b
```

Verify installation:

```powershell
ollama list
```

Make sure Ollama is running before starting the API.

## Environment Configuration

Create a `.env` file in the project root:

```env
LLM_PROVIDER=ollama
LLM_MODEL=qwen3:1.7b
LLM_TEMPERATURE=0.2
OLLAMA_BASE_URL=http://localhost:11434

TAVILY_API_KEY=your_tavily_api_key
```

Replace the placeholder with your actual Tavily API key.

Never commit `.env` or expose API keys publicly.

## Install Dependencies

From the project root, activate the virtual environment and run:

```powershell
python -m pip install -e ".[dev]"
```

## Run the API

```powershell
uvicorn research_assistant.api:app --reload
```

API base URL:

http://127.0.0.1:8000

Interactive API documentation:

http://127.0.0.1:8000/docs

## Health Check

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Expected response:

```json
{
  "status": "healthy"
}
```

## Research Task Input

The API caller must provide one or more research tasks along with the research question.

The system validates the supplied tasks and dispatches them to parallel Research Agent workers. Automatic task generation from the research question is not currently implemented.

## Submit a Research Request

Use the following PowerShell command:

```powershell
Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/research" `
  -Method Post `
  -ContentType "application/json" `
  -Body '{
    "research_question": "What are recent developments in artificial intelligence?",
    "research_tasks": [
      {
        "task_id": "task_1",
        "topic": "AI developments",
        "instructions": "Find important recent AI developments.",
        "expected_output": "A summary of major developments.",
        "priority": 1
      }
    ]
  }'
```

The API returns a session ID, execution status, final report, and error records when available.

## Run Tests

```powershell
python -m pytest -v
```

## Run Ruff

```powershell
ruff check .
```

## Reliability Principles

- Do not present unsupported claims as verified facts.
- Validate evidence references.
- Preserve source metadata and citations.
- Report missing evidence and uncertainty.
- Handle research tool failures explicitly.
- Limit research cycles.
- Test core functionality automatically.

## Project Scope

This is the initial text-based research assistant.

The project focuses on agent orchestration, evidence-grounded research, verification, report generation, and reliability.

Features outside the initial scope will be introduced only when required by the engineering roadmap.

## License

License not yet specified.
