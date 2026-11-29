from __future__ import annotations

import operator
from datetime import UTC, datetime
from typing import Annotated, Literal, NotRequired, Required, TypedDict

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

# -------------------------------------------------------------------
# Shared Pydantic configuration
# -------------------------------------------------------------------


class SchemaModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )


# -------------------------------------------------------------------
# Research planning
# -------------------------------------------------------------------


class ResearchTask(SchemaModel):
    task_id: str
    topic: str
    instructions: str
    expected_output: str
    priority: int = Field(default=1, ge=1, le=5)


class ResearchPlan(SchemaModel):
    """Validated plan produced by the research planner."""

    planning_summary: str
    tasks: list[ResearchTask]

    @model_validator(mode="after")
    def validate_tasks(self):
        if not self.tasks:
            raise ValueError("A research plan must contain at least one task.")

        task_ids = [task.task_id for task in self.tasks]

        if len(task_ids) != len(set(task_ids)):
            raise ValueError("Research task IDs must be unique.")

        return self



# -------------------------------------------------------------------
# Evidence provenance: source metadata and citations
# -------------------------------------------------------------------


class SourceMetadata(SchemaModel):
    source_id: str
    title: str
    url: HttpUrl
    publisher: str | None = None
    published_at: datetime | None = None
    accessed_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC)
    )


class Citation(SchemaModel):
    citation_id: str
    source_id: str
    locator: str | None = None
    quoted_text: str | None = None


class EvidenceRecord(SchemaModel):
    evidence_id: str
    task_id: str
    content: str
    sources: list[SourceMetadata] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    relevance_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    @model_validator(mode="after")
    def validate_source_references(self) -> EvidenceRecord:
        source_ids = [source.source_id for source in self.sources]
        citation_ids = [citation.citation_id for citation in self.citations]

        if len(source_ids) != len(set(source_ids)):
            raise ValueError("Duplicate source_id found in evidence record")

        if len(citation_ids) != len(set(citation_ids)):
            raise ValueError("Duplicate citation_id found in evidence record")

        known_source_ids = set(source_ids)

        for citation in self.citations:
            if citation.source_id not in known_source_ids:
                raise ValueError(
                    f"Citation references unknown source_id: {citation.source_id}"
                )

        return self



# -------------------------------------------------------------------
# Evidence analysis
# -------------------------------------------------------------------


class AnalysisFinding(SchemaModel):
    """A research finding linked to collected evidence."""

    finding_id: str
    statement: str
    explanation: str
    supporting_evidence_ids: list[str] = Field(default_factory=list)


class AnalysisResult(SchemaModel):
    """Structured analysis produced from research evidence."""

    summary: str
    findings: list[AnalysisFinding] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_findings(self) -> AnalysisResult:
        if not self.summary.strip():
            raise ValueError("Analysis summary must not be empty.")

        finding_ids = [finding.finding_id for finding in self.findings]

        if len(finding_ids) != len(set(finding_ids)):
            raise ValueError("Analysis finding IDs must be unique.")

        return self


# -------------------------------------------------------------------
# Research execution tracking
# -------------------------------------------------------------------


class TaskOutcome(SchemaModel):
    task_id: str
    status: Literal["completed", "failed", "partial"]
    evidence_count: int = Field(default=0, ge=0)
    summary: str | None = None


# -------------------------------------------------------------------
# Evidence review
# -------------------------------------------------------------------


class ReviewDecision(SchemaModel):
    sufficient: bool
    needs_more_research: bool
    gaps: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    feedback: str
    recommended_next_tasks: list[ResearchTask] = Field(
        default_factory=list
    )


# -------------------------------------------------------------------
# Error tracking
# -------------------------------------------------------------------


class ErrorRecord(SchemaModel):
    node: str
    error_type: str
    message: str
    retryable: bool = False
    attempt: int = Field(default=1, ge=1)
    occurred_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC)
    )


# -------------------------------------------------------------------
# Final research report
# -------------------------------------------------------------------


class FinalReport(SchemaModel):
    """Validated final report produced by the synthesizer."""

    content: str
    used_evidence_ids: list[str] = Field(default_factory=list)
    used_citation_ids: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    generated_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC)
    )

    @model_validator(mode="after")
    def validate_report_references(self) -> FinalReport:
        if not self.content.strip():
            raise ValueError("Final report content must not be empty.")

        if len(self.used_evidence_ids) != len(set(self.used_evidence_ids)):
            raise ValueError("Duplicate evidence IDs found in final report.")

        if len(self.used_citation_ids) != len(set(self.used_citation_ids)):
            raise ValueError("Duplicate citation IDs found in final report.")

        return self

# -------------------------------------------------------------------
# LangGraph shared state
# -------------------------------------------------------------------


class ResearchState(TypedDict, total=False):
    # Initial input
    research_question: Required[str]
    session_id: Required[str]

    # Planning
    research_tasks: list[ResearchTask]

    # Parallel research outputs
    evidence: Annotated[list[EvidenceRecord], operator.add]
    task_outcomes: Annotated[list[TaskOutcome], operator.add]
    # Analysis output
    analysis_result: AnalysisResult

    # Review decisions
    review_decision: ReviewDecision
    review_history: Annotated[list[ReviewDecision], operator.add]

    # Research loop control
    research_cycle: int
    max_research_cycles: NotRequired[int]

    # Error tracking
    errors: Annotated[list[ErrorRecord], operator.add]

    # Final output
    final_report: FinalReport
    status: Literal[
        "pending",
        "planning",
        "researching",
        "reviewing",
        "synthesizing",
        "completed",
        "failed",
    ]
