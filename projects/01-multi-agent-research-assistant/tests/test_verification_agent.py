
import pytest

from research_assistant.agents import verification
from research_assistant.schemas.state import (
    AnalysisFinding,
    AnalysisResult,
    EvidenceRecord,
    ReviewDecision,
)


@pytest.fixture
def sample_analysis():
    return AnalysisResult(
        summary="The research indicates market growth.",
        findings=[
            AnalysisFinding(
                finding_id="finding-1",
                statement="The market is growing.",
                explanation="The supplied evidence reports market growth.",
                supporting_evidence_ids=["evidence-1"],
            )
        ],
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
        assert schema is ReviewDecision
        return FakeStructuredModel(self.response)


@pytest.mark.anyio
async def test_verification_without_evidence_does_not_call_llm(
    monkeypatch,
    sample_analysis,
):
    def fail_if_called():
        pytest.fail("LLM should not be called without evidence.")

    monkeypatch.setattr(
        verification,
        "create_chat_model",
        fail_if_called,
    )

    result = await verification.verify_analysis(
        sample_analysis,
        [],
    )

    assert isinstance(result, ReviewDecision)
    assert result.sufficient is False
    assert result.needs_more_research is True


@pytest.mark.anyio
async def test_verification_accepts_valid_evidence_references(
    monkeypatch,
    sample_analysis,
    sample_evidence,
):
    expected_result = ReviewDecision(
        sufficient=True,
        needs_more_research=False,
        gaps=[],
        contradictions=[],
        feedback="The finding is supported by the supplied evidence.",
        recommended_next_tasks=[],
    )

    monkeypatch.setattr(
        verification,
        "create_chat_model",
        lambda: FakeChatModel(expected_result),
    )

    result = await verification.verify_analysis(
        sample_analysis,
        sample_evidence,
    )

    assert result == expected_result
    assert result.sufficient is True


@pytest.mark.anyio
async def test_verification_rejects_unknown_evidence_ids(
    monkeypatch,
    sample_evidence,
):
    invalid_analysis = AnalysisResult(
        summary="Research summary.",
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
        verification,
        "create_chat_model",
        lambda: pytest.fail("LLM should not be called for invalid evidence IDs."),
    )

    with pytest.raises(ValueError, match="unknown evidence IDs"):
        await verification.verify_analysis(
            invalid_analysis,
            sample_evidence,
        )


@pytest.mark.anyio
async def test_verification_rejects_findings_without_evidence(
    monkeypatch,
    sample_evidence,
):
    invalid_analysis = AnalysisResult(
        summary="Research summary.",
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
        verification,
        "create_chat_model",
        lambda: pytest.fail("LLM should not be called for unsupported findings."),
    )

    with pytest.raises(ValueError, match="no supporting evidence"):
        await verification.verify_analysis(
            invalid_analysis,
            sample_evidence,
        )
