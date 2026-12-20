import json
from unittest.mock import patch

import pytest

from backend.agents.validation_agent import validate_evidence_analysis

EVIDENCE = (
    "Study A reports an association between sleep duration "
    "and diabetes risk. Source: PMID-TEST-001"
)

CLAIM = "Study A reports an association between sleep duration and diabetes risk."

ANALYSIS = f"{CLAIM} Source: PMID-TEST-001"


def test_validation_agent_uses_selected_models_for_each_stage() -> None:
    with patch(
        "backend.agents.validation_agent.generate",
        side_effect=[
            json.dumps([1]),
            "SUPPORTED",
        ],
    ) as mocked_generate:
        result = validate_evidence_analysis(
            "Sleep duration and diabetes risk?",
            EVIDENCE,
            ANALYSIS,
        )

    assert CLAIM in result
    assert "DETERMINISTIC EVIDENCE INTEGRITY CHECKS" in result
    assert "Overall integrity: PASS" in result

    assert mocked_generate.call_count == 2

    calls = mocked_generate.call_args_list

    assert calls[0].kwargs["model"] == "qwen2.5:1.5b"
    assert calls[1].kwargs["model"] == "qwen2.5:3b"

    for call in calls:
        assert call.kwargs["base_url"] == "http://127.0.0.1:11434"
        assert call.kwargs["timeout_seconds"] == 120


def test_validation_agent_includes_source_grounding_rules() -> None:
    with patch(
        "backend.agents.validation_agent.generate",
        side_effect=[
            json.dumps([1]),
            "SUPPORTED",
        ],
    ) as mocked_generate:
        validate_evidence_analysis(
            "Sleep duration and diabetes risk?",
            EVIDENCE,
            ANALYSIS,
        )

    extraction_prompt = mocked_generate.call_args_list[0].args[0]
    classification_prompt = mocked_generate.call_args_list[1].args[0]

    assert "FACTUAL CLAIM SENTENCE SELECTOR" in extraction_prompt
    assert "Return only the original sentence numbers as integers." in (
        extraction_prompt
    )
    assert f"1. {CLAIM}" in extraction_prompt
    assert "Never copy, paraphrase, summarize or rewrite sentences." in (
        extraction_prompt
    )

    assert "Use only supplied retrieved evidence." in classification_prompt
    assert "UNSUPPORTED:" in classification_prompt
    assert "A matching citation does not establish claim support." in (
        classification_prompt
    )
    assert "Never infer causality, population or methodology." in (
        classification_prompt
    )
    assert "PMID-TEST-001" in classification_prompt


def test_validation_agent_detects_fabricated_original_quotation() -> None:
    quoted_claim = "Reduced sleep increases type 2 diabetes risk."

    analysis = (
        'Study A states: "Reduced sleep increases type 2 diabetes risk." '
        "Source: PMID-TEST-001"
    )

    with patch(
        "backend.agents.validation_agent.generate",
        side_effect=[
            json.dumps([1]),
            "UNSUPPORTED",
        ],
    ):
        result = validate_evidence_analysis(
            "Sleep duration and diabetes risk?",
            EVIDENCE,
            analysis,
        )

    assert "Overall integrity: FAIL" in result
    assert quoted_claim in result


def test_validation_agent_rejects_non_verbatim_extracted_claim() -> None:
    fabricated_claim = "Reduced sleep increases type 2 diabetes risk."

    with (
        patch(
            "backend.agents.validation_agent.generate",
            return_value=json.dumps([fabricated_claim]),
        ) as mocked_generate,
        pytest.raises(
            ValueError,
            match="not an exact substring",
        ),
    ):
        validate_evidence_analysis(
            "Sleep duration and diabetes risk?",
            EVIDENCE,
            ANALYSIS,
        )

    mocked_generate.assert_called_once()


def test_validation_agent_rejects_out_of_range_sentence_index() -> None:
    with (
        patch(
            "backend.agents.validation_agent.generate",
            return_value=json.dumps([99]),
        ) as mocked_generate,
        pytest.raises(
            ValueError,
            match="Invalid extracted sentence index",
        ),
    ):
        validate_evidence_analysis(
            "Sleep duration and diabetes risk?",
            EVIDENCE,
            ANALYSIS,
        )

    mocked_generate.assert_called_once()


def test_validation_agent_rejects_empty_extraction() -> None:
    with (
        patch(
            "backend.agents.validation_agent.generate",
            return_value=json.dumps([]),
        ) as mocked_generate,
        pytest.raises(
            ValueError,
            match="Claim extraction selected no factual sentences",
        ),
    ):
        validate_evidence_analysis(
            "Sleep duration and diabetes risk?",
            EVIDENCE,
            ANALYSIS,
        )

    mocked_generate.assert_called_once()


def test_validation_agent_detects_unknown_source_in_validation_report() -> None:
    analysis = "Study A reports an association. Source: PMID-TEST-999"

    with patch(
        "backend.agents.validation_agent.generate",
        side_effect=[
            json.dumps([1]),
            "UNSUPPORTED",
        ],
    ):
        result = validate_evidence_analysis(
            "Sleep duration and diabetes risk?",
            EVIDENCE,
            analysis,
        )

    assert "Overall integrity: FAIL" in result
    assert "PMID-TEST-999" in result
    assert "Unknown source identifiers:" in result


def test_validation_agent_detects_study_source_mismatch() -> None:
    evidence = (
        "Study A reports an association. Source: PMID-TEST-001\n"
        "Study B reports participant enrollment procedures. "
        "Source: PMID-TEST-002"
    )

    analysis = "Study A reports an association. Source: PMID-TEST-002"

    with patch(
        "backend.agents.validation_agent.generate",
        side_effect=[
            json.dumps([1]),
            "UNSUPPORTED",
        ],
    ):
        result = validate_evidence_analysis(
            "Sleep duration and diabetes risk?",
            evidence,
            analysis,
        )

    assert "Overall integrity: FAIL" in result
    assert "Generated validation report:" in result
    assert "PMID-TEST-001" in result
    assert "PMID-TEST-002" in result

    original_section, report_section = result.split(
        "- Generated validation report:",
        maxsplit=1,
    )

    assert "- Study-to-source mapping status: FAIL" in original_section
    assert "- Study-to-source mapping status: NOT_CHECKED" in report_section


def test_validation_agent_reports_semantic_verification_limitation() -> None:
    with patch(
        "backend.agents.validation_agent.generate",
        side_effect=[
            json.dumps([1]),
            "SUPPORTED",
        ],
    ):
        result = validate_evidence_analysis(
            "Sleep duration and diabetes risk?",
            EVIDENCE,
            ANALYSIS,
        )

    assert (
        "Semantic classification and deterministic integrity are separate results."
    ) in result

    assert (
        "Deterministic integrity does not establish semantic claim support."
    ) in result


@pytest.mark.parametrize(
    "extraction_response",
    [
        json.dumps([CLAIM]),
        json.dumps({"claims": [CLAIM]}),
        f"```json\n{json.dumps({'claims': [CLAIM]})}\n```",
    ],
)
def test_validation_agent_accepts_supported_extraction_json_formats(
    extraction_response: str,
) -> None:
    with patch(
        "backend.agents.validation_agent.generate",
        side_effect=[
            extraction_response,
            "SUPPORTED",
        ],
    ):
        result = validate_evidence_analysis(
            "Sleep duration and diabetes risk?",
            EVIDENCE,
            ANALYSIS,
        )

    assert CLAIM in result
    assert "Overall integrity: PASS" in result


@pytest.mark.parametrize(
    ("question", "evidence", "analysis"),
    [
        ("", EVIDENCE, ANALYSIS),
        ("Sleep duration and diabetes risk?", "", ANALYSIS),
        ("Sleep duration and diabetes risk?", EVIDENCE, ""),
    ],
)
def test_validation_agent_rejects_empty_inputs(
    question: str,
    evidence: str,
    analysis: str,
) -> None:
    with (
        patch("backend.agents.validation_agent.generate") as mocked_generate,
        pytest.raises(ValueError),
    ):
        validate_evidence_analysis(
            question,
            evidence,
            analysis,
        )

    mocked_generate.assert_not_called()
