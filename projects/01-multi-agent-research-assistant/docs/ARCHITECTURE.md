
# System Architecture

## 1. Overview

The Multi-Agent Research Assistant is a bounded, evidence-grounded
research workflow built with LangGraph.

It uses four agents:

1. Research Agent
2. Analysis Agent
3. Verification Agent
4. Report Agent

Task validation and dispatch are handled by deterministic
LangGraph orchestration logic. They are not separate agents.

## 2. Architecture Diagram

```mermaid
flowchart TD
    A["User"] --> B["FastAPI: POST /research"]
    B --> C["Request Validation: Pydantic"]
    C --> D["LangGraph StateGraph"]

    D --> E["Initialize Shared State"]
    E --> F["Task Validation and Dispatch"]

    F --> G1["Research Agent 1"]
    F --> G2["Research Agent 2"]
    F --> G3["Research Agent N"]

    G1 --> H["Tavily Search Tool"]
    G2 --> H
    G3 --> H

    H --> I["Evidence Collection"]
    I --> J["Analysis Agent"]

    J --> K["Verification Agent"]
    K --> L{"Evidence Sufficient?"}

    L -->|"No, cycles remain"| M["Prepare Follow-up Tasks"]
    M --> F

    L -->|"Yes or maximum cycles reached"| N["Report Agent"]

    N --> O["Final Report"]
    O --> P["FastAPI Response"]
    P --> A
```

## 3. Agent Responsibilities

### Research Agent

- Searches external sources using Tavily.
- Collects relevant evidence.
- Preserves source metadata and citations.
- Reports task outcomes and errors.

### Analysis Agent

- Analyzes collected evidence.
- Identifies findings and relationships.
- References supporting evidence IDs.
- Records limitations and uncertainty.

### Verification Agent

- Checks analysis findings against evidence.
- Identifies unsupported claims and contradictions.
- Determines whether additional research is needed.
- Recommends follow-up tasks when necessary.

### Report Agent

- Produces the final structured report.
- Includes analysis findings and collected evidence.
- Preserves citation references.
- Reports limitations and unresolved issues.
- Implemented as a deterministic report generator (`synthesizer_node`), not an LLM-powered agent.

## 4. Shared State

LangGraph manages the workflow through a shared ResearchState.

Important state fields include:

- research_question
- research_tasks
- evidence
- task_outcomes
- analysis_result
- review_decision
- review_history
- errors
- research_cycle
- max_research_cycles
- final_report
- status

## 5. Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.13 |
| Agent Framework | LangGraph |
| API | FastAPI |
| Data Validation | Pydantic |
| Research Tool | Tavily |
| Local LLM | Ollama |
| Testing | pytest |
| Linting | Ruff |
| Version Control | Git |

## 6. Reliability Controls

- Structured data validation with Pydantic.
- Evidence ID validation.
- Evidence-grounded findings.
- Explicit error records.
- Bounded research cycles.
- Follow-up research when required.
- Automated tests for core components.
