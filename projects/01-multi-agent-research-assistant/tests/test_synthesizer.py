import pytest

from research_assistant.graph.builder import (
    synthesizer_node,
    validate_evidence_integrity,
)
from research_assistant.schemas.state import (
    AnalysisFinding,
    AnalysisResult,
    Citation,
    EvidenceRecord,
    ReviewDecision,
    SourceMetadata,
    TaskOutcome,
)


def test_synthesizer_includes_evidence_and_citations():
    evidence = EvidenceRecord(
        evidence_id="evidence_001",
        task_id="task_001",
        content="LangGraph supports graph-based agent orchestration.",
        sources=[
            SourceMetadata(
                source_id="source_001",
                title="LangGraph Documentation",
                url="https://docs.langchain.com/oss/python/langgraph/overview",
            )
        ],
        citations=[
            Citation(
                citation_id="citation_001",
                source_id="source_001",
                locator="Overview",
            )
        ],
    )

    result = synthesizer_node(
        {
            "research_question": "How does LangGraph support agent orchestration?",
            "evidence": [evidence],
        }
    )

    report = result["final_report"]

    assert result["status"] == "completed"
    assert report.used_evidence_ids == ["evidence_001"]
    assert report.used_citation_ids == ["citation_001"]
    assert "LangGraph supports graph-based agent orchestration." in report.content
    assert "LangGraph Documentation" in report.content
    assert "[citation_001]" in report.content
    assert report.limitations == []


def test_synthesizer_reports_missing_evidence():
    result = synthesizer_node(
        {
            "research_question": "What are the benefits of multi-agent systems?",
            "evidence": [],
        }
    )

    report = result["final_report"]

    assert result["status"] == "completed"
    assert report.used_evidence_ids == []
    assert report.used_citation_ids == []
    assert report.limitations
    assert "No evidence was collected" in report.content


def test_synthesizer_includes_review_gaps_and_contradictions():
    decision = ReviewDecision(
        sufficient=False,
        needs_more_research=True,
        gaps=["Missing performance comparison."],
        contradictions=["Sources disagree about scalability."],
        feedback="More research is required.",
    )

    outcome = TaskOutcome(
        task_id="task_001",
        status="partial",
        evidence_count=1,
        summary="Partial research completed.",
    )

    result = synthesizer_node(
        {
            "research_question": "How scalable are multi-agent systems?",
            "evidence": [],
            "review_decision": decision,
            "task_outcomes": [outcome],
        }
    )

    report = result["final_report"]

    assert "Missing performance comparison." in report.limitations
    assert any(
        "Unresolved contradictions" in limitation
        for limitation in report.limitations
    )
    assert any(
        "task_001" in limitation
        for limitation in report.limitations
    )
    assert "Limitations and Uncertainty" in report.content
    

def make_evidence(
    evidence_id: str,
    source_id: str = "source_001",
    citation_id: str = "citation_001",
    title: str = "LangGraph Documentation",
    locator: str = "Overview",
) -> EvidenceRecord:
    return EvidenceRecord(
        evidence_id=evidence_id,
        task_id="task_001",
        content=f"Evidence content for {evidence_id}.",
        sources=[
            SourceMetadata(
                source_id=source_id,
                title=title,
                url="https://docs.langchain.com/oss/python/langgraph/overview",
            )
        ],
        citations=[
            Citation(
                citation_id=citation_id,
                source_id=source_id,
                locator=locator,
            )
        ],
    )


def test_integrity_validator_rejects_duplicate_evidence_ids():
    records = [
        make_evidence("evidence_001"),
        make_evidence("evidence_001"),
    ]

    with pytest.raises(ValueError, match="Duplicate evidence ID"):
        validate_evidence_integrity(records)


def test_integrity_validator_rejects_conflicting_source_metadata():
    records = [
        make_evidence("evidence_001", title="Original Title"),
        make_evidence("evidence_002", title="Different Title"),
    ]

    with pytest.raises(ValueError, match="Conflicting source metadata"):
        validate_evidence_integrity(records)


def test_integrity_validator_rejects_conflicting_citation_details():
    records = [
        make_evidence("evidence_001", locator="Overview"),
        make_evidence("evidence_002", locator="Different Section"),
    ]

    with pytest.raises(ValueError, match="Conflicting citation details"):
        validate_evidence_integrity(records)


def test_integrity_validator_allows_identical_reused_citations():
    records = [
        make_evidence("evidence_001"),
        make_evidence("evidence_002"),
    ]

    validate_evidence_integrity(records)

def test_synthesizer_includes_analysis_summary_and_findings():
    evidence = make_evidence("evidence_001")

    analysis = AnalysisResult(
        summary="The research indicates that LangGraph supports structured orchestration.",
        findings=[
            AnalysisFinding(
                finding_id="finding_001",
                statement="LangGraph supports graph-based orchestration.",
                explanation="The evidence describes its graph-based workflow capabilities.",
                supporting_evidence_ids=["evidence_001"],
            )
        ],
        limitations=["The evidence does not compare alternative frameworks."],
    )

    result = synthesizer_node(
        {
            "research_question": "How does LangGraph support agent orchestration?",
            "evidence": [evidence],
            "analysis_result": analysis,
        }
    )

    report = result["final_report"]

    assert analysis.summary in report.content
    assert "LangGraph supports graph-based orchestration." in report.content
    assert "finding_001" in report.content
    assert "evidence_001" in report.content
    assert "The evidence does not compare alternative frameworks." in report.limitations


def test_synthesizer_rejects_unknown_analysis_evidence_ids():
    evidence = make_evidence("evidence_001")

    analysis = AnalysisResult(
        summary="Research analysis summary.",
        findings=[
            AnalysisFinding(
                finding_id="finding_001",
                statement="An unsupported finding.",
                explanation="This finding references unavailable evidence.",
                supporting_evidence_ids=["unknown_evidence"],
            )
        ],
    )

    with pytest.raises(ValueError, match="unknown evidence"):
        synthesizer_node(
            {
                "research_question": "Test research question",
                "evidence": [evidence],
                "analysis_result": analysis,
            }
        )