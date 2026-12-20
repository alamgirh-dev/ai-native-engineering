from unittest.mock import patch

import pytest

from backend.agents.evidence_analyzer import analyze_evidence


def test_evidence_analyzer_uses_selected_generation_model() -> None:
    expected = "Evidence analysis completed."

    with patch(
        "backend.agents.evidence_analyzer.generate",
        return_value=expected,
    ) as mocked_generate:
        result = analyze_evidence(
            "Sleep duration and diabetes risk?",
            "Study A reports an association. Source: PMID-TEST-001",
        )

    assert result == expected
    mocked_generate.assert_called_once()

    kwargs = mocked_generate.call_args.kwargs

    assert kwargs["base_url"] == "http://127.0.0.1:11434"
    assert kwargs["model"] == "granite3.3:2b"
    assert kwargs["timeout_seconds"] == 120


def test_evidence_analyzer_includes_source_grounding_rules() -> None:
    with patch(
        "backend.agents.evidence_analyzer.generate",
        return_value="Evidence analysis completed.",
    ) as mocked_generate:
        analyze_evidence(
            "Sleep duration and diabetes risk?",
            "Study A reports an association. Source: PMID-TEST-001",
        )

    prompt = mocked_generate.call_args.args[0]

    assert "STRICT SOURCE-ONLY ANALYSIS" in prompt
    assert "Do not use prior knowledge" in prompt
    assert "Do not infer positive or negative association directions" in prompt
    assert "Do not infer causality" in prompt
    assert "Never fabricate citations or statistics" in prompt
    assert "PMID-TEST-001" in prompt


@pytest.mark.parametrize(
    ("question", "evidence"),
    [
        ("", "Study A reports an association."),
        ("Sleep and diabetes risk?", ""),
        (" ", " "),
    ],
)
def test_evidence_analyzer_rejects_empty_inputs(
    question: str,
    evidence: str,
) -> None:
    with (
        patch("backend.agents.evidence_analyzer.generate") as mocked_generate,
        pytest.raises(ValueError),
    ):
        analyze_evidence(question, evidence)

    mocked_generate.assert_not_called()
