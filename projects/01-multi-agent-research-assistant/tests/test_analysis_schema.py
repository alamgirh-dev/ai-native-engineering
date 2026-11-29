
import pytest
from pydantic import ValidationError

from research_assistant.schemas.state import (
    AnalysisFinding,
    AnalysisResult,
)


def test_analysis_result_accepts_valid_data():
    result = AnalysisResult(
        summary="The research indicates positive growth.",
        findings=[
            AnalysisFinding(
                finding_id="finding-1",
                statement="Market demand is increasing.",
                explanation="Multiple sources report increasing demand.",
                supporting_evidence_ids=["evidence-1", "evidence-2"],
            )
        ],
        limitations=["The available data is limited."],
    )

    assert result.summary == "The research indicates positive growth."
    assert len(result.findings) == 1
    assert result.findings[0].supporting_evidence_ids == [
        "evidence-1",
        "evidence-2",
    ]


def test_analysis_result_rejects_empty_summary():
    with pytest.raises(ValidationError):
        AnalysisResult(summary=" ")


def test_analysis_result_rejects_duplicate_finding_ids():
    with pytest.raises(ValidationError):
        AnalysisResult(
            summary="Research summary.",
            findings=[
                AnalysisFinding(
                    finding_id="finding-1",
                    statement="First finding.",
                    explanation="First explanation.",
                ),
                AnalysisFinding(
                    finding_id="finding-1",
                    statement="Second finding.",
                    explanation="Second explanation.",
                ),
            ],
        )


def test_analysis_result_defaults_empty_lists():
    result = AnalysisResult(
        summary="Research summary.",
    )

    assert result.findings == []
    assert result.limitations == []
