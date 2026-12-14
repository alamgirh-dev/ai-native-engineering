import json
from io import BytesIO
from unittest.mock import Mock

import pytest

from multi_agent_biomedical_research_assistant import analysis
from multi_agent_biomedical_research_assistant.analysis import (
    OllamaEvidenceAnalyzer,
    create_evidence_analysis_node,
)


def test_evidence_analysis_node_synthesizes_retrieved_evidence() -> None:
    question = "What cardiovascular outcomes are associated with type 2 diabetes?"
    subtasks = [
        "Identify cardiovascular outcomes.",
        "Determine the study designs.",
    ]
    retrieved_evidence = [
        {
            "pmid": "12345678",
            "title": "Example biomedical study",
            "abstract": "Example biomedical evidence.",
            "source_url": "https://pubmed.ncbi.nlm.nih.gov/12345678/",
        }
    ]
    expected_analysis = "Synthesized biomedical evidence."
    analyzer = Mock(return_value=expected_analysis)

    node = create_evidence_analysis_node(analyzer)

    result = node(
        {
            "question": question,
            "subtasks": subtasks,
            "retrieved_evidence": retrieved_evidence,
        }
    )

    analyzer.assert_called_once_with(
        question,
        subtasks,
        retrieved_evidence,
    )
    assert result == {
        "evidence_analysis": expected_analysis,
    }


def test_ollama_evidence_analyzer_normalizes_markdown_pmid_headings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retrieved_evidence = [
        {
            "pmid": "43168141",
            "title": "Study A",
            "abstract": "Evidence A",
        },
        {
            "pmid": "43163599",
            "title": "Study B",
            "abstract": "Evidence B",
        },
    ]

    generated_analysis = (
        "## Evidence-by-Evidence Audit\n"
        "### PMID: 43168141\n"
        "Study A findings.\n"
        "### PMID: 43163599\n"
        "Study B findings."
    )

    response_body = json.dumps({"response": generated_analysis}).encode("utf-8")

    monkeypatch.setattr(
        analysis,
        "urlopen",
        lambda request, timeout: BytesIO(response_body),
    )

    analyzer = OllamaEvidenceAnalyzer()

    result = analyzer(
        "Research question",
        [],
        retrieved_evidence,
    )

    assert "### [PMID: 43168141]" in result
    assert "### [PMID: 43163599]" in result


def test_ollama_evidence_analyzer_normalizes_bold_and_bullet_pmid_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retrieved_evidence = [
        {"pmid": "43168141", "title": "Study A", "abstract": "Evidence A"},
        {"pmid": "43163599", "title": "Study B", "abstract": "Evidence B"},
        {"pmid": "43157860", "title": "Study C", "abstract": "Evidence C"},
        {"pmid": "43151774", "title": "Study D", "abstract": "Evidence D"},
        {"pmid": "43150001", "title": "Study E", "abstract": "Evidence E"},
    ]

    generated_analysis = """\
**PMID: 43150001**
**PMID**: 43168141
**PMID:** 43163599
- **PMID**: 43157860
- **PMID:** 43151774"""

    response_body = json.dumps({"response": generated_analysis}).encode("utf-8")

    monkeypatch.setattr(
        analysis,
        "urlopen",
        lambda request, timeout: BytesIO(response_body),
    )

    analyzer = OllamaEvidenceAnalyzer()

    result = analyzer(
        "Research question",
        [],
        retrieved_evidence,
    )

    for pmid in ("43168141", "43163599", "43157860", "43151774", "43150001"):
        assert f"[PMID: {pmid}]" in result


def test_ollama_evidence_analyzer_rejects_unknown_pmid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retrieved_evidence = [
        {
            "pmid": "43163599",
            "title": "Study A",
            "abstract": "Evidence A",
        }
    ]

    generated_analysis = (
        "## Evidence-by-Evidence Audit\n"
        "### PMID: 43163599\n"
        "Study A findings [PMID: 43163599].\n\n"
        "## Overall Findings\n"
        "Incorrect citation [PMID: 431639]."
    )

    response_body = json.dumps({"response": generated_analysis}).encode("utf-8")

    monkeypatch.setattr(
        analysis,
        "urlopen",
        lambda request, timeout: BytesIO(response_body),
    )

    analyzer = OllamaEvidenceAnalyzer()

    with pytest.raises(RuntimeError) as exc_info:
        analyzer(
            "Research question",
            [],
            retrieved_evidence,
        )

    assert str(exc_info.value) == ("Evidence analysis contains unknown PMID(s): 431639")


def test_ollama_evidence_analyzer_refuses_empty_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call = Mock()
    monkeypatch.setattr(analysis, "urlopen", call)

    with pytest.raises(ValueError, match="No evidence was retrieved"):
        OllamaEvidenceAnalyzer()("Research question", [], [])

    call.assert_not_called()
