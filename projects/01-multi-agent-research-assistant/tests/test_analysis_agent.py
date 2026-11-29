
import pytest

from research_assistant.agents import analysis
from research_assistant.schemas.state import (
    AnalysisFinding,
    AnalysisResult,
    EvidenceRecord,
)


@pytest.fixture
def sample_evidence():
    return [
        EvidenceRecord(
            evidence_id="evidence-1",
            task_id="task-1",
            content="The market grew by 10 percent.",
            sources=[],
            citations=[],
        )
    ]


class FakeStructuredModel:
    def __init__(self, response):
        self.response = response

    async def ainvoke(self, prompt):
        return self.response


class FakeChatModel:
    def __init__(self, response):
        self.response = response

    def with_structured_output(self, schema):
        assert schema is AnalysisResult
        return FakeStructuredModel(self.response)


@pytest.mark.anyio
async def test_analysis_without_evidence_does_not_call_llm(monkeypatch):
    def fail_if_called():
        pytest.fail("LLM should not be called without evidence.")

    monkeypatch.setattr(analysis, "create_chat_model", fail_if_called)

    result = await analysis.analyze_evidence([])

    assert isinstance(result, AnalysisResult)
    assert result.findings == []
    assert "No research evidence" in result.summary


@pytest.mark.anyio
async def test_analysis_accepts_valid_evidence_references(
    monkeypatch,
    sample_evidence,
):
    expected_result = AnalysisResult(
        summary="The market shows positive growth.",
        findings=[
            AnalysisFinding(
                finding_id="finding-1",
                statement="The market grew by 10 percent.",
                explanation="The supplied evidence reports 10 percent growth.",
                supporting_evidence_ids=["evidence-1"],
            )
        ],
    )

    monkeypatch.setattr(
        analysis,
        "create_chat_model",
        lambda: FakeChatModel(expected_result),
    )

    result = await analysis.analyze_evidence(sample_evidence)

    assert result == expected_result
    assert result.findings[0].supporting_evidence_ids == ["evidence-1"]


@pytest.mark.anyio
async def test_analysis_excludes_unknown_evidence_ids(
    monkeypatch,
    sample_evidence,
):
    invalid_result = AnalysisResult(
        summary="Analysis summary.",
        findings=[
            AnalysisFinding(
                finding_id="finding-1",
                statement="Unsupported finding.",
                explanation="This references unavailable evidence.",
                supporting_evidence_ids=["unknown-evidence"],
            )
        ],
    )

    monkeypatch.setattr(
        analysis,
        "create_chat_model",
        lambda: FakeChatModel(invalid_result),
    )

    result = await analysis.analyze_evidence(sample_evidence)

    assert result.findings == []
    assert any(
        "unknown evidence IDs" in limitation
        for limitation in result.limitations
    )


@pytest.mark.anyio
async def test_analysis_excludes_findings_without_evidence(
    monkeypatch,
    sample_evidence,
):
    invalid_result = AnalysisResult(
        summary="Analysis summary.",
        findings=[
            AnalysisFinding(
                finding_id="finding-1",
                statement="Unsupported finding.",
                explanation="No supporting evidence was provided.",
                supporting_evidence_ids=[],
            )
        ],
    )

    monkeypatch.setattr(
        analysis,
        "create_chat_model",
        lambda: FakeChatModel(invalid_result),
    )

    result = await analysis.analyze_evidence(sample_evidence)

    assert result.findings == []
    assert any(
        "no supporting evidence" in limitation
        for limitation in result.limitations
    )
