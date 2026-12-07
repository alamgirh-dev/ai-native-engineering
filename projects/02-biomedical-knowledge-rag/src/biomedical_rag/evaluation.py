"""Evaluation metrics for biomedical information retrieval."""

import math
from collections.abc import Iterable, Sequence

from biomedical_rag.schemas.evaluation import RelevanceJudgment


def precision_at_k(
    ranked_ids: Sequence[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Calculate the proportion of relevant results in the top k positions."""

    _validate_k(k)

    relevant_count = sum(chunk_id in relevant_ids for chunk_id in ranked_ids[:k])

    return relevant_count / k


def recall_at_k(
    ranked_ids: Sequence[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Calculate the proportion of all relevant results retrieved in the top k."""

    _validate_k(k)

    if not relevant_ids:
        return 0.0

    relevant_count = sum(chunk_id in relevant_ids for chunk_id in ranked_ids[:k])

    return relevant_count / len(relevant_ids)


def reciprocal_rank(
    ranked_ids: Sequence[str],
    relevant_ids: set[str],
) -> float:
    """Return the reciprocal rank of the first relevant result."""

    for rank, chunk_id in enumerate(ranked_ids, start=1):
        if chunk_id in relevant_ids:
            return 1.0 / rank

    return 0.0


def mean_reciprocal_rank(
    rankings: Sequence[Sequence[str]],
    relevant_by_query: Sequence[set[str]],
) -> float:
    """Calculate mean reciprocal rank across multiple queries."""

    if not rankings:
        raise ValueError("Evaluation must contain at least one query.")

    if len(rankings) != len(relevant_by_query):
        raise ValueError(
            "Rankings and relevance judgments must contain the same number of queries."
        )

    reciprocal_ranks = [
        reciprocal_rank(ranked_ids, relevant_ids)
        for ranked_ids, relevant_ids in zip(
            rankings,
            relevant_by_query,
            strict=True,
        )
    ]

    return sum(reciprocal_ranks) / len(reciprocal_ranks)


def ndcg_at_k(
    ranked_ids: Sequence[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Calculate normalized discounted cumulative gain at k using binary relevance."""

    _validate_k(k)

    if not relevant_ids:
        return 0.0

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, chunk_id in enumerate(ranked_ids[:k], start=1)
        if chunk_id in relevant_ids
    )

    ideal_relevant_count = min(len(relevant_ids), k)

    ideal_dcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_relevant_count + 1))
    return dcg / ideal_dcg


def graded_ndcg_at_k(
    ranked_ids: Sequence[str],
    relevance_by_id: dict[str, int],
    k: int,
) -> float:
    """Calculate normalized discounted cumulative gain using graded relevance."""

    _validate_k(k)

    if any(
        isinstance(relevance, bool) or not isinstance(relevance, int) or not 0 <= relevance <= 2
        for relevance in relevance_by_id.values()
    ):
        raise ValueError("Relevance scores must be integers between 0 and 2.")

    def gain(relevance: int) -> float:
        return float(2**relevance - 1)

    dcg = sum(
        gain(relevance_by_id.get(document_id, 0)) / math.log2(rank + 1)
        for rank, document_id in enumerate(ranked_ids[:k], start=1)
    )

    ideal_relevances = sorted(relevance_by_id.values(), reverse=True)[:k]

    ideal_dcg = sum(
        gain(relevance) / math.log2(rank + 1)
        for rank, relevance in enumerate(ideal_relevances, start=1)
    )

    if ideal_dcg == 0.0:
        return 0.0

    return dcg / ideal_dcg


def deduplicate_document_ranking(
    ranked_document_ids: Iterable[str],
) -> list[str]:
    """Preserve ranking order while keeping each document only once."""

    return list(dict.fromkeys(ranked_document_ids))


def build_relevance_by_query(
    judgments: Sequence[RelevanceJudgment],
) -> dict[str, dict[str, int]]:
    """Group graded document relevance judgments by query ID."""

    relevance_by_query: dict[str, dict[str, int]] = {}

    for judgment in judgments:
        query_judgments = relevance_by_query.setdefault(judgment.query_id, {})

        if judgment.document_id in query_judgments:
            raise ValueError(
                "Duplicate relevance judgment for "
                f"query {judgment.query_id!r} and document {judgment.document_id!r}."
            )

        query_judgments[judgment.document_id] = judgment.relevance

    return relevance_by_query


def evaluate_retrieval_rankings(
    rankings: dict[str, Sequence[str]],
    relevance_by_query: dict[str, dict[str, int]],
    k: int = 5,
) -> dict[str, float]:
    """Calculate mean retrieval metrics across a set of evaluated queries."""

    if not rankings:
        raise ValueError("Evaluation must contain at least one query.")

    if set(rankings) != set(relevance_by_query):
        raise ValueError("Rankings and relevance judgments must contain the same query IDs.")

    precision_scores: list[float] = []
    recall_scores: list[float] = []
    reciprocal_rank_scores: list[float] = []
    ndcg_scores: list[float] = []

    for query_id, ranked_ids in rankings.items():
        unique_ranked_ids = deduplicate_document_ranking(ranked_ids)
        relevance = relevance_by_query[query_id]
        relevant_ids = {document_id for document_id, score in relevance.items() if score > 0}

        precision_scores.append(precision_at_k(unique_ranked_ids, relevant_ids, k))
        recall_scores.append(recall_at_k(unique_ranked_ids, relevant_ids, k))
        reciprocal_rank_scores.append(reciprocal_rank(unique_ranked_ids, relevant_ids))
        ndcg_scores.append(graded_ndcg_at_k(unique_ranked_ids, relevance, k))

    query_count = len(rankings)

    return {
        "precision_at_k": sum(precision_scores) / query_count,
        "recall_at_k": sum(recall_scores) / query_count,
        "mrr": sum(reciprocal_rank_scores) / query_count,
        "ndcg_at_k": sum(ndcg_scores) / query_count,
    }


def _validate_k(k: int) -> None:
    """Ensure the requested ranking cutoff is positive."""
    if k <= 0:
        raise ValueError("k must be greater than zero.")
