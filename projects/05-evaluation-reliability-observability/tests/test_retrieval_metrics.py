import pytest

from ai_evaluation_reliability_observability.retrieval_metrics import (
    calculate_retrieval_metrics,
    context_precision,
    context_recall,
    precision_at_k,
    recall_at_k,
)


def test_precision_at_k_uses_k_as_denominator() -> None:
    result = precision_at_k(
        ["DOC-001"],
        ["DOC-001", "DOC-002"],
        3,
    )

    assert result == pytest.approx(1 / 3)


def test_precision_at_k_respects_retrieval_cutoff() -> None:
    result = precision_at_k(
        ["DOC-001", "DOC-002", "DOC-003"],
        ["DOC-001", "DOC-003"],
        2,
    )

    assert result == pytest.approx(0.5)


def test_recall_at_k_uses_total_relevant_documents() -> None:
    result = recall_at_k(
        ["DOC-001", "DOC-003"],
        ["DOC-001", "DOC-002", "DOC-003"],
        2,
    )

    assert result == pytest.approx(2 / 3)


def test_context_precision_calculates_document_overlap() -> None:
    result = context_precision(
        ["DOC-001", "DOC-003", "DOC-004"],
        ["DOC-001", "DOC-002", "DOC-003"],
    )

    assert result == pytest.approx(2 / 3)


def test_context_recall_calculates_relevant_document_coverage() -> None:
    result = context_recall(
        ["DOC-001", "DOC-003"],
        ["DOC-001", "DOC-002", "DOC-003"],
    )

    assert result == pytest.approx(2 / 3)


def test_context_precision_returns_none_for_empty_retrieval() -> None:
    result = context_precision(
        [],
        ["DOC-001"],
    )

    assert result is None


def test_recall_returns_none_without_relevant_documents() -> None:
    assert recall_at_k(["DOC-001"], [], 3) is None
    assert context_recall(["DOC-001"], []) is None


def test_calculate_retrieval_metrics_returns_all_metrics() -> None:
    result = calculate_retrieval_metrics(
        ["DOC-001", "DOC-003", "DOC-004"],
        ["DOC-001", "DOC-002", "DOC-003"],
        3,
    )

    assert result == {
        "precision_at_k": pytest.approx(2 / 3),
        "recall_at_k": pytest.approx(2 / 3),
        "context_precision": pytest.approx(2 / 3),
        "context_recall": pytest.approx(2 / 3),
    }


@pytest.mark.parametrize("invalid_k", [0, -1, True, 1.5])
def test_precision_at_k_rejects_invalid_k(invalid_k: object) -> None:
    with pytest.raises(ValueError, match="'k' must be a positive integer"):
        precision_at_k(
            ["DOC-001"],
            ["DOC-001"],
            invalid_k,
        )


def test_precision_at_k_rejects_duplicate_retrieved_ids() -> None:
    with pytest.raises(ValueError, match="duplicate document IDs"):
        precision_at_k(
            ["DOC-001", "DOC-001"],
            ["DOC-001"],
            2,
        )


def test_precision_at_k_rejects_duplicate_relevant_ids() -> None:
    with pytest.raises(ValueError, match="duplicate document IDs"):
        precision_at_k(
            ["DOC-001"],
            ["DOC-001", "DOC-001"],
            2,
        )


def test_precision_at_k_rejects_empty_document_ids() -> None:
    with pytest.raises(ValueError, match="invalid document ID"):
        precision_at_k(
            ["DOC-001", " "],
            ["DOC-001"],
            2,
        )


def test_precision_at_k_rejects_string_instead_of_sequence() -> None:
    with pytest.raises(TypeError, match="must be a sequence"):
        precision_at_k(
            "DOC-001",
            ["DOC-001"],
            1,
        )
