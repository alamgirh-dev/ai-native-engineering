from pathlib import Path

import pytest

from ai_evaluation_reliability_observability.evaluation_runner import (
    EvaluationRunError,
    run_retrieval_evaluation,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = PROJECT_ROOT / "data" / "evaluation" / "rag_test_cases.json"


def _complete_retrieval_results() -> dict[str, list[str]]:
    return {
        "RAG-001": ["DOC-001"],
        "RAG-002": ["DOC-002", "DOC-003"],
        "RAG-003": ["DOC-003"],
        "RAG-004": [],
    }


def test_runs_complete_retrieval_evaluation() -> None:
    result = run_retrieval_evaluation(
        DATASET_PATH,
        _complete_retrieval_results(),
        3,
    )

    assert result["dataset_id"] == "phase5-rag-baseline-v1"

    assert result["summary"] == {
        "total_cases": 4,
        "evaluated_case_count": 3,
        "excluded_case_count": 1,
    }

    assert result["aggregate_metrics"]["precision_at_k"]["mean"] == pytest.approx(4 / 9)

    assert result["aggregate_metrics"]["recall_at_k"]["mean"] == pytest.approx(1.0)


def test_rejects_missing_case_results() -> None:
    retrieval_results = _complete_retrieval_results()
    del retrieval_results["RAG-003"]

    with pytest.raises(
        EvaluationRunError,
        match="Missing retrieval results",
    ):
        run_retrieval_evaluation(DATASET_PATH, retrieval_results, 3)


def test_rejects_unknown_case_id() -> None:
    retrieval_results = _complete_retrieval_results()
    retrieval_results["RAG-999"] = []

    with pytest.raises(
        EvaluationRunError,
        match="Unknown evaluation case IDs",
    ):
        run_retrieval_evaluation(DATASET_PATH, retrieval_results, 3)


def test_rejects_unknown_retrieved_document_id() -> None:
    retrieval_results = _complete_retrieval_results()
    retrieval_results["RAG-001"] = ["DOC-UNKNOWN"]

    with pytest.raises(
        EvaluationRunError,
        match="unknown retrieved document IDs",
    ):
        run_retrieval_evaluation(DATASET_PATH, retrieval_results, 3)


@pytest.mark.parametrize("invalid_k", [0, -1, True, 1.5])
def test_rejects_invalid_k(invalid_k: object) -> None:
    with pytest.raises(
        EvaluationRunError,
        match="positive integer",
    ):
        run_retrieval_evaluation(
            DATASET_PATH,
            _complete_retrieval_results(),
            invalid_k,
        )


def test_rejects_non_mapping_retrieval_results() -> None:
    with pytest.raises(
        EvaluationRunError,
        match="must be a mapping",
    ):
        run_retrieval_evaluation(
            DATASET_PATH,
            [],
            3,
        )
