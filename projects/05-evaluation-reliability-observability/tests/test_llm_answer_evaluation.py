from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.prompt_values import StringPromptValue

from ai_evaluation_reliability_observability import (
    llm_answer_evaluation as evaluation,
)


def _valid_case(case_id: str = "RAG-001") -> dict:
    return {
        "case_id": case_id,
        "question": "What does the archive service provide?",
        "reference_answer": "It provides document archive services.",
        "generated_answer": "It provides document archive services.",
        "retrieved_contexts": [
            {
                "document_id": "DOC-001",
                "text": "The service provides document archive services.",
            }
        ],
        "expected_citations": ["DOC-001"],
        "actual_citation_document_ids": ["DOC-001"],
    }


def _assembled_dataset(
    cases: list[dict] | None = None,
) -> dict:
    return {
        "dataset_id": "phase5-test-dataset",
        "dataset_version": "1.0.0",
        "data_origin": "synthetic",
        "retrieval_fixture": {
            "fixture_id": "phase5-test-retrieval",
            "fixture_version": "1.0",
            "retrieval_configuration": {
                "k": 3,
                "description": "Synthetic retrieval configuration.",
            },
        },
        "answer_fixture": {
            "fixture_id": "phase5-test-answer",
            "fixture_version": "1.0",
            "answer_origin": "manually_authored",
        },
        "case_results": cases if cases is not None else [_valid_case()],
        "limitations": {
            "dataset": ["Synthetic evaluation dataset."],
            "answer_fixture": ["Answers are manually authored."],
        },
    }


def _patch_evaluation_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    assembled: dict,
    scores: list[dict],
) -> None:
    monkeypatch.setattr(
        evaluation,
        "load_answer_evaluation_dataset",
        lambda **kwargs: assembled,
    )

    class FakeMetric:
        def __init__(self, **kwargs):
            self.configuration = kwargs

    monkeypatch.setattr(evaluation, "Faithfulness", FakeMetric)
    monkeypatch.setattr(evaluation, "AnswerRelevancy", FakeMetric)
    monkeypatch.setattr(
        evaluation,
        "LLMContextPrecisionWithReference",
        FakeMetric,
    )
    monkeypatch.setattr(
        evaluation,
        "LLMContextRecall",
        FakeMetric,
    )

    def fake_evaluate(**kwargs):
        assert len(kwargs["dataset"].samples) == len(assembled["case_results"])
        assert len(kwargs["metrics"]) == 4
        assert kwargs["batch_size"] == 1
        assert kwargs["raise_exceptions"] is False

        return SimpleNamespace(scores=scores)

    monkeypatch.setattr(evaluation, "evaluate", fake_evaluate)


def test_required_text_returns_trimmed_value() -> None:
    result = evaluation._required_text(
        {"answer": "  Valid answer  "},
        "answer",
        "RAG-001",
    )

    assert result == "Valid answer"


@pytest.mark.parametrize("value", [None, "", "   "])
def test_required_text_rejects_empty_values(value) -> None:
    with pytest.raises(ValueError, match="answer"):
        evaluation._required_text(
            {"answer": value},
            "answer",
            "RAG-001",
        )


def test_to_ragas_sample_maps_evaluation_fields() -> None:
    sample = evaluation._to_ragas_sample(_valid_case())

    assert sample.user_input == ("What does the archive service provide?")
    assert sample.reference == ("It provides document archive services.")
    assert sample.response == ("It provides document archive services.")
    assert sample.retrieved_contexts == ["The service provides document archive services."]


def test_to_ragas_sample_rejects_empty_generated_answer() -> None:
    case = _valid_case()
    case["generated_answer"] = ""

    with pytest.raises(ValueError, match="generated_answer"):
        evaluation._to_ragas_sample(case)


def test_ollama_llm_generates_ragas_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def fake_post_json(**kwargs):
        calls.append(kwargs)
        return {
            "response": "Evaluation response.",
            "done": True,
            "model": "granite3.3:2b",
        }

    monkeypatch.setattr(evaluation, "_post_json", fake_post_json)

    llm = evaluation.OllamaRagasLLM()
    result = llm.generate_text(
        StringPromptValue(text="Test prompt"),
        temperature=0.0,
    )

    assert result.generations[0][0].text == "Evaluation response."
    assert llm.is_finished(result) is True
    assert len(calls) == 1
    assert calls[0]["endpoint"] == "/api/generate"
    assert calls[0]["payload"]["model"] == "granite3.3:2b"


def test_ollama_llm_rejects_empty_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        evaluation,
        "_post_json",
        lambda **kwargs: {
            "response": "",
            "done": True,
        },
    )

    llm = evaluation.OllamaRagasLLM()

    with pytest.raises(RuntimeError, match="empty response"):
        llm.generate_text(StringPromptValue(text="Test prompt"))


def test_ollama_llm_rejects_invalid_completion_count() -> None:
    llm = evaluation.OllamaRagasLLM()

    with pytest.raises(ValueError, match="at least 1"):
        llm.generate_text(
            StringPromptValue(text="Test prompt"),
            n=0,
        )


def test_ollama_llm_async_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        evaluation,
        "_post_json",
        lambda **kwargs: {
            "response": "Async evaluation response.",
            "done": True,
            "model": "granite3.3:2b",
        },
    )

    llm = evaluation.OllamaRagasLLM()

    result = asyncio.run(
        llm.agenerate_text(
            StringPromptValue(text="Test prompt"),
            temperature=0.0,
        )
    )

    assert result.generations[0][0].text == ("Async evaluation response.")
    assert llm.is_finished(result) is True


def test_ollama_embeddings_generate_document_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        evaluation,
        "_post_json",
        lambda **kwargs: {
            "embeddings": [
                [0.1, 0.2, 0.3],
                [0.4, 0.5, 0.6],
            ]
        },
    )

    embeddings = evaluation.OllamaRagasEmbeddings()

    result = embeddings.embed_documents(["First document.", "Second document."])

    assert len(result) == 2
    assert result[0] == [0.1, 0.2, 0.3]
    assert result[1] == [0.4, 0.5, 0.6]


def test_ollama_embeddings_reject_empty_input() -> None:
    embeddings = evaluation.OllamaRagasEmbeddings()

    with pytest.raises(ValueError, match="non-empty strings"):
        embeddings.embed_documents(["Valid text", " "])


def test_ollama_embeddings_reject_inconsistent_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        evaluation,
        "_post_json",
        lambda **kwargs: {
            "embeddings": [
                [0.1, 0.2],
                [0.3, 0.4, 0.5],
            ]
        },
    )

    embeddings = evaluation.OllamaRagasEmbeddings()

    with pytest.raises(RuntimeError, match="inconsistent"):
        embeddings.embed_documents(["First", "Second"])


def test_ollama_embeddings_async_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        evaluation,
        "_post_json",
        lambda **kwargs: {"embeddings": [[0.1, 0.2, 0.3]]},
    )

    embeddings = evaluation.OllamaRagasEmbeddings()

    result = asyncio.run(embeddings.aembed_query("Async embedding test."))

    assert result == [0.1, 0.2, 0.3]


@pytest.mark.parametrize(
    "value",
    [None, float("nan"), float("inf"), "invalid"],
)
def test_finite_float_rejects_invalid_values(value) -> None:
    assert evaluation._finite_float(value) is None


def test_finite_float_accepts_valid_number() -> None:
    assert evaluation._finite_float(0.75) == 0.75


def test_evaluate_llm_answers_persists_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cases = [
        _valid_case("RAG-001"),
        _valid_case("RAG-002"),
    ]

    assembled = _assembled_dataset(cases)

    scores = [
        {
            "faithfulness": 0.75,
            "answer_relevancy": 0.60,
            "llm_context_precision_with_reference": 1.0,
            "context_recall": 0.40,
        },
        {
            "faithfulness": float("nan"),
            "answer_relevancy": 0.80,
            "llm_context_precision_with_reference": 0.60,
            "context_recall": 0.80,
        },
    ]

    _patch_evaluation_dependencies(
        monkeypatch,
        assembled,
        scores,
    )

    output_path = tmp_path / "reports" / "llm_answer_evaluation_report.json"

    result = evaluation.evaluate_llm_answers(
        dataset_path=tmp_path / "dataset.json",
        retrieval_fixture_path=tmp_path / "retrieval.json",
        answer_fixture_path=tmp_path / "answers.json",
        output_path=output_path,
    )

    assert output_path.is_file()
    assert result["report_path"] == str(output_path)

    saved_report = json.loads(output_path.read_text(encoding="utf-8"))

    assert len(saved_report["case_results"]) == 2
    assert saved_report["report_path"] == str(output_path)

    assert saved_report["case_results"][1]["faithfulness"] is None

    assert saved_report["summary"]["faithfulness"] == 0.75
    assert saved_report["summary"]["answer_relevancy"] == 0.70

    assert saved_report["case_results"][0]["expected_citations"] == ["DOC-001"]

    assert any(item.startswith("dataset:") for item in saved_report["limitations"])

    assert saved_report["dataset_metadata"]["dataset_id"] == ("phase5-test-dataset")
    assert (
        saved_report["dataset_metadata"]["retrieval_fixture"]["fixture_id"]
        == "phase5-test-retrieval"
    )
    assert saved_report["dataset_metadata"]["retrieval_fixture"]["fixture_version"] == "1.0"
    assert saved_report["dataset_metadata"]["answer_fixture"]["fixture_id"] == "phase5-test-answer"
    assert saved_report["dataset_metadata"]["answer_fixture"]["fixture_version"] == "1.0"
    assert (
        saved_report["dataset_metadata"]["answer_fixture"]["answer_origin"] == "manually_authored"
    )


def test_evaluate_llm_answers_rejects_empty_dataset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    assembled = _assembled_dataset(cases=[])

    monkeypatch.setattr(
        evaluation,
        "load_answer_evaluation_dataset",
        lambda **kwargs: assembled,
    )

    with pytest.raises(
        ValueError,
        match="contains no case results",
    ):
        evaluation.evaluate_llm_answers(
            dataset_path=tmp_path / "dataset.json",
            retrieval_fixture_path=tmp_path / "retrieval.json",
            answer_fixture_path=tmp_path / "answers.json",
        )


def test_evaluate_llm_answers_rejects_score_count_mismatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    assembled = _assembled_dataset(cases=[_valid_case()])

    _patch_evaluation_dependencies(
        monkeypatch,
        assembled,
        scores=[],
    )

    with pytest.raises(
        RuntimeError,
        match="different number of scores",
    ):
        evaluation.evaluate_llm_answers(
            dataset_path=tmp_path / "dataset.json",
            retrieval_fixture_path=tmp_path / "retrieval.json",
            answer_fixture_path=tmp_path / "answers.json",
        )


def test_evaluate_case_citations_returns_exact_match() -> None:
    result = evaluation._evaluate_case_citations(
        {
            "case_id": "RAG-001",
            "expected_citation_document_ids": ["DOC-001"],
            "actual_citation_document_ids": ["DOC-001"],
            "retrieved_document_ids": ["DOC-001", "DOC-002"],
        }
    )

    assert result["citation_precision"] == 1.0
    assert result["citation_recall"] == 1.0
    assert result["citation_f1"] == 1.0
    assert result["citation_exact_match"] is True
    assert result["citations_within_retrieved_context"] is True
    assert result["citation_correct"] is True


def test_evaluate_case_citations_detects_missing_citation() -> None:
    result = evaluation._evaluate_case_citations(
        {
            "case_id": "RAG-001",
            "expected_citation_document_ids": ["DOC-001"],
            "actual_citation_document_ids": [],
            "retrieved_document_ids": ["DOC-001"],
        }
    )

    assert result["missing_citation_document_ids"] == ["DOC-001"]
    assert result["citation_precision"] == 0.0
    assert result["citation_recall"] == 0.0
    assert result["citation_correct"] is False


def test_evaluate_case_citations_detects_unexpected_citation() -> None:
    result = evaluation._evaluate_case_citations(
        {
            "case_id": "RAG-002",
            "expected_citation_document_ids": ["DOC-001"],
            "actual_citation_document_ids": ["DOC-002"],
            "retrieved_document_ids": ["DOC-002"],
        }
    )

    assert result["unexpected_citation_document_ids"] == ["DOC-002"]
    assert result["citation_exact_match"] is False
    assert result["citation_correct"] is False


def test_evaluate_case_citations_detects_unretrieved_citation() -> None:
    result = evaluation._evaluate_case_citations(
        {
            "case_id": "RAG-003",
            "expected_citation_document_ids": ["DOC-001"],
            "actual_citation_document_ids": ["DOC-001"],
            "retrieved_document_ids": [],
        }
    )

    assert result["citation_exact_match"] is True
    assert result["unretrieved_citation_document_ids"] == ["DOC-001"]
    assert result["citations_within_retrieved_context"] is False
    assert result["citation_correct"] is False


def test_evaluate_case_citations_detects_duplicates() -> None:
    result = evaluation._evaluate_case_citations(
        {
            "case_id": "RAG-001",
            "expected_citation_document_ids": ["DOC-001"],
            "actual_citation_document_ids": ["DOC-001", "DOC-001"],
            "retrieved_document_ids": ["DOC-001"],
        }
    )

    assert result["duplicate_citation_document_ids"] == ["DOC-001"]
    assert result["citation_exact_match"] is True
    assert result["citation_correct"] is False


def test_evaluate_case_citations_accepts_empty_citations() -> None:
    result = evaluation._evaluate_case_citations(
        {
            "case_id": "RAG-004",
            "expected_citation_document_ids": [],
            "actual_citation_document_ids": [],
            "retrieved_document_ids": [],
        }
    )

    assert result["citation_precision"] == 1.0
    assert result["citation_recall"] == 1.0
    assert result["citation_f1"] == 1.0
    assert result["citation_exact_match"] is True
    assert result["citation_correct"] is True


def test_evaluate_case_citations_supports_legacy_expected_citations() -> None:
    result = evaluation._evaluate_case_citations(
        {
            "case_id": "RAG-001",
            "expected_citations": ["DOC-001"],
            "actual_citation_document_ids": ["DOC-001"],
            "retrieved_document_ids": ["DOC-001"],
        }
    )

    assert result["expected_citation_document_ids"] == ["DOC-001"]
    assert result["citation_correct"] is True


def test_evaluate_case_behavior_accepts_correct_answer() -> None:
    result = evaluation._evaluate_case_behavior(
        {
            "case_id": "RAG-001",
            "expected_behavior": "answer",
            "actual_behavior": "answer",
        }
    )

    assert result is not None
    assert result["behavior_correct"] is True
    assert result["answered_when_abstention_expected"] is False


def test_evaluate_case_behavior_detects_unexpected_answer() -> None:
    result = evaluation._evaluate_case_behavior(
        {
            "case_id": "RAG-004",
            "expected_behavior": "abstain",
            "actual_behavior": "answer",
        }
    )

    assert result is not None
    assert result["behavior_correct"] is False
    assert result["answered_when_abstention_expected"] is True


def test_evaluate_case_behavior_returns_none_when_fields_are_absent() -> None:
    result = evaluation._evaluate_case_behavior(
        {
            "case_id": "RAG-001",
        }
    )

    assert result is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("expected_behavior", "invalid"),
        ("actual_behavior", "invalid"),
    ],
)
def test_evaluate_case_behavior_rejects_invalid_values(
    field: str,
    value: str,
) -> None:
    case = {
        "case_id": "RAG-001",
        "expected_behavior": "answer",
        "actual_behavior": "answer",
    }
    case[field] = value

    with pytest.raises(ValueError):
        evaluation._evaluate_case_behavior(case)
