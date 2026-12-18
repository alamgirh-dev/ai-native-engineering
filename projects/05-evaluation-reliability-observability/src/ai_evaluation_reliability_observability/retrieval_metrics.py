from __future__ import annotations

from collections.abc import Sequence


def _validate_document_ids(
    document_ids: Sequence[str],
    field_name: str,
) -> tuple[str, ...]:
    """Validate and normalize an ordered collection of document IDs."""

    if isinstance(document_ids, (str, bytes)) or not isinstance(
        document_ids,
        Sequence,
    ):
        raise TypeError(f"'{field_name}' must be a sequence of document IDs.")

    normalized = tuple(document_ids)

    if any(
        not isinstance(document_id, str) or not document_id.strip() for document_id in normalized
    ):
        raise ValueError(f"'{field_name}' contains an invalid document ID.")

    if len(normalized) != len(set(normalized)):
        raise ValueError(f"'{field_name}' contains duplicate document IDs.")

    return normalized


def _validate_k(k: int) -> None:
    """Validate the retrieval cutoff."""

    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("'k' must be a positive integer.")


def precision_at_k(
    retrieved_document_ids: Sequence[str],
    relevant_document_ids: Sequence[str],
    k: int,
) -> float:
    """Calculate Precision@K using binary document relevance.

    Missing retrieval positions are treated as non-relevant.
    Therefore, the denominator is always k.
    """

    _validate_k(k)

    retrieved = _validate_document_ids(
        retrieved_document_ids,
        "retrieved_document_ids",
    )
    relevant = set(
        _validate_document_ids(
            relevant_document_ids,
            "relevant_document_ids",
        )
    )

    relevant_retrieved = sum(document_id in relevant for document_id in retrieved[:k])

    return relevant_retrieved / k


def recall_at_k(
    retrieved_document_ids: Sequence[str],
    relevant_document_ids: Sequence[str],
    k: int,
) -> float | None:
    """Calculate Recall@K against the known relevant document set.

    Returns None when no relevant documents are defined.
    """

    _validate_k(k)

    retrieved = _validate_document_ids(
        retrieved_document_ids,
        "retrieved_document_ids",
    )
    relevant = set(
        _validate_document_ids(
            relevant_document_ids,
            "relevant_document_ids",
        )
    )

    if not relevant:
        return None

    relevant_retrieved = sum(document_id in relevant for document_id in retrieved[:k])

    return relevant_retrieved / len(relevant)


def context_precision(
    retrieved_document_ids: Sequence[str],
    relevant_document_ids: Sequence[str],
) -> float | None:
    """Calculate document-level context precision.

    This is a deterministic document-overlap proxy, not an
    LLM-based semantic context precision evaluation.
    """

    retrieved = _validate_document_ids(
        retrieved_document_ids,
        "retrieved_document_ids",
    )
    relevant = set(
        _validate_document_ids(
            relevant_document_ids,
            "relevant_document_ids",
        )
    )

    if not retrieved:
        return None

    relevant_retrieved = sum(document_id in relevant for document_id in retrieved)

    return relevant_retrieved / len(retrieved)


def context_recall(
    retrieved_document_ids: Sequence[str],
    relevant_document_ids: Sequence[str],
) -> float | None:
    """Calculate document-level context recall.

    This measures relevant document coverage, not claim-level
    evidence completeness.
    """

    retrieved = _validate_document_ids(
        retrieved_document_ids,
        "retrieved_document_ids",
    )
    relevant = set(
        _validate_document_ids(
            relevant_document_ids,
            "relevant_document_ids",
        )
    )

    if not relevant:
        return None

    relevant_retrieved = sum(document_id in relevant for document_id in retrieved)

    return relevant_retrieved / len(relevant)


def calculate_retrieval_metrics(
    retrieved_document_ids: Sequence[str],
    relevant_document_ids: Sequence[str],
    k: int,
) -> dict[str, float | None]:
    """Calculate the supported custom document-level retrieval metrics."""

    return {
        "precision_at_k": precision_at_k(
            retrieved_document_ids,
            relevant_document_ids,
            k,
        ),
        "recall_at_k": recall_at_k(
            retrieved_document_ids,
            relevant_document_ids,
            k,
        ),
        "context_precision": context_precision(
            retrieved_document_ids,
            relevant_document_ids,
        ),
        "context_recall": context_recall(
            retrieved_document_ids,
            relevant_document_ids,
        ),
    }
