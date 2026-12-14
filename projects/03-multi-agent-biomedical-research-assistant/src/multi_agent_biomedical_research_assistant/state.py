from typing import Any, TypedDict


class BiomedicalResearchState(TypedDict, total=False):
    """Shared state for the multi-agent biomedical research workflow."""

    question: str
    subtasks: list[str]
    retrieved_evidence: list[dict[str, Any]]
    evidence_analysis: str
    validation_result: dict[str, Any]
    summary: str
    final_answer: str
    workflow_trace: list[dict[str, Any]]
