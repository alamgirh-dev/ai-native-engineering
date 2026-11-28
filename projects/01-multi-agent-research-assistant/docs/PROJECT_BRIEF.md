
# Multi-Agent Research Assistant

## 1. Project Overview

A production-oriented AI research assistant built with LangGraph.

The system accepts a research question, plans the research,
collects evidence from external sources, evaluates the evidence,
and generates a structured report with citations.

## 2. Primary Goal

Build a reliable multi-agent system that demonstrates:

- Agent orchestration with LangGraph
- Shared state management
- Task planning and delegation
- Tool integration
- Evidence-based research
- Citation generation
- Quality evaluation
- Error handling and observability

## 3. Target User

Developers, researchers, analysts, and knowledge workers
who need structured, source-grounded research.

## 4. Core Workflow

1. User submits a research question.
2. Planner analyzes the question and creates research tasks.
3. Research agents investigate the assigned topics.
4. Evidence is collected with source metadata.
5. Reviewer evaluates evidence quality and identifies gaps.
6. The workflow decides whether additional research is needed.
7. Synthesizer generates the final report.
8. The system returns the report with citations and limitations.

## 5. Initial Agent Responsibilities

### Planner Agent
- Understand the research question.
- Break it into focused research tasks.
- Define the research strategy.

### Researcher Agent
- Search for relevant information.
- Extract useful evidence.
- Preserve source references.

### Reviewer Agent
- Evaluate relevance and evidence quality.
- Identify missing information and contradictions.
- Request additional research when necessary.

### Synthesizer Agent
- Combine verified evidence.
- Generate a structured report.
- Attach citations to supported claims.
- Explain uncertainty and limitations.

## 6. Technical Direction

- Language: Python 3.13
- Agent framework: LangGraph
- API framework: FastAPI
- Data validation: Pydantic
- Testing: pytest
- Linting: Ruff
- Containerization: Docker
- Version control: Git

Additional infrastructure will be introduced when required.

## 7. Quality and Reliability Requirements

- No unsupported factual claims presented as verified facts.
- Important claims must have traceable sources.
- Missing evidence must be communicated.
- Conflicting evidence must not be silently ignored.
- Tool failures must be handled explicitly.
- Agent execution must have defined limits.
- The system must be testable and observable.

## 8. Initial Scope

The first version will focus on text-based research.

Out of scope initially:
- Multi-user SaaS authentication
- Billing and subscription management
- Mobile applications
- Autonomous execution without limits
- High-impact medical or legal recommendations

## 9. Initial Success Criteria

The first working version should:

- Accept a research question.
- Generate a research plan.
- Execute multiple research tasks.
- Collect source-grounded evidence.
- Review evidence quality.
- Produce a structured report with citations.
- Handle incomplete research and tool failures.
- Pass automated tests.

## 10. Engineering Principle

Build first.
Understand concepts when needed.
Measure quality.
Improve reliability.
Ship working software.
