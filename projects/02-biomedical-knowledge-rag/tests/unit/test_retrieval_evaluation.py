"""Unit tests for biomedical retrieval evaluation metrics."""

import math

import pytest

from biomedical_rag.evaluation import (
    build_relevance_by_query,
    deduplicate_document_ranking,
    evaluate_retrieval_rankings,
    graded_ndcg_at_k,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_precision_at_k_counts_relevant_results_in_top_k() -> None:
    ranked_ids = ["chunk-1", "chunk-2", "chunk-3", "chunk-4"]
    relevant_ids = {"chunk-2", "chunk-4"}

    assert precision_at_k(ranked_ids, relevant_ids, k=3) == pytest.approx(1 / 3)


def test_precision_at_k_uses_k_as_denominator_when_fewer_results_exist() -> None:
    ranked_ids = ["chunk-1"]
    relevant_ids = {"chunk-1", "chunk-2"}

    assert precision_at_k(ranked_ids, relevant_ids, k=3) == pytest.approx(1 / 3)


def test_precision_at_k_returns_zero_for_no_relevant_results() -> None:
    assert precision_at_k(["chunk-1", "chunk-2"], {"chunk-3"}, k=2) == 0.0


def test_precision_at_k_returns_zero_for_empty_ranking() -> None:
    assert precision_at_k([], {"chunk-1"}, k=3) == 0.0


def test_recall_at_k_counts_relevant_results_in_top_k() -> None:
    ranked_ids = ["chunk-1", "chunk-2", "chunk-3", "chunk-4"]
    relevant_ids = {"chunk-2", "chunk-4", "chunk-5"}

    assert recall_at_k(ranked_ids, relevant_ids, k=3) == pytest.approx(1 / 3)


def test_recall_at_k_returns_zero_when_no_relevant_ids_exist() -> None:
    assert recall_at_k(["chunk-1", "chunk-2"], set(), k=2) == 0.0


def test_reciprocal_rank_uses_position_of_first_relevant_result() -> None:
    ranked_ids = ["chunk-1", "chunk-2", "chunk-3"]
    relevant_ids = {"chunk-3"}

    assert reciprocal_rank(ranked_ids, relevant_ids) == pytest.approx(1 / 3)


def test_reciprocal_rank_returns_zero_when_no_relevant_result_exists() -> None:
    assert reciprocal_rank(["chunk-1", "chunk-2"], {"chunk-3"}) == 0.0


def test_reciprocal_rank_returns_zero_for_empty_ranking() -> None:
    assert reciprocal_rank([], {"chunk-1"}) == 0.0


def test_mean_reciprocal_rank_averages_query_reciprocal_ranks() -> None:
    rankings = [
        ["chunk-a", "chunk-b"],
        ["chunk-c", "chunk-d"],
        ["chunk-e"],
    ]
    relevant_by_query = [
        {"chunk-a"},
        {"chunk-d"},
        {"chunk-f"},
    ]

    assert mean_reciprocal_rank(rankings, relevant_by_query) == pytest.approx(0.5)


def test_mean_reciprocal_rank_rejects_mismatched_query_counts() -> None:
    rankings = [["chunk-a"], ["chunk-b"]]
    relevant_by_query = [{"chunk-a"}]

    with pytest.raises(ValueError, match="same number of queries"):
        mean_reciprocal_rank(rankings, relevant_by_query)


def test_mean_reciprocal_rank_rejects_empty_evaluation_set() -> None:
    with pytest.raises(ValueError, match="at least one query"):
        mean_reciprocal_rank([], [])


def test_ndcg_at_k_calculates_discounted_gain() -> None:
    ranked_ids = ["chunk-1", "chunk-2", "chunk-3"]
    relevant_ids = {"chunk-2", "chunk-3"}

    actual = ndcg_at_k(ranked_ids, relevant_ids, k=3)
    expected_dcg = (1 / math.log2(3)) + (1 / math.log2(4))
    ideal_dcg = 1 + (1 / math.log2(3))

    assert actual == pytest.approx(expected_dcg / ideal_dcg)


def test_ndcg_at_k_returns_zero_when_no_relevant_result_exists() -> None:
    assert ndcg_at_k(["chunk-1", "chunk-2"], {"chunk-3"}, k=2) == 0.0


def test_ndcg_at_k_returns_zero_for_empty_ranking() -> None:
    assert ndcg_at_k([], {"chunk-1"}, k=3) == 0.0


@pytest.mark.parametrize("metric", [precision_at_k, recall_at_k, ndcg_at_k])
@pytest.mark.parametrize("invalid_k", [0, -1])
def test_metrics_reject_non_positive_k(metric, invalid_k: int) -> None:
    with pytest.raises(ValueError, match="k must be greater than zero"):
        metric(["chunk-1"], {"chunk-1"}, k=invalid_k)


def test_graded_ndcg_at_k_uses_relevance_grades() -> None:
    ranked_ids = ["doc-1", "doc-2", "doc-3"]
    relevance_by_id = {
        "doc-1": 1,
        "doc-2": 2,
        "doc-3": 0,
    }

    actual = graded_ndcg_at_k(ranked_ids, relevance_by_id, k=3)

    gains = [1.0, 3.0, 0.0]
    dcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, start=1))
    ideal_dcg = 3.0 + (1.0 / math.log2(3))

    assert actual == pytest.approx(dcg / ideal_dcg)


def test_graded_ndcg_at_k_returns_zero_without_relevant_documents() -> None:
    assert (
        graded_ndcg_at_k(
            ["doc-1", "doc-2"],
            {"doc-1": 0, "doc-2": 0},
            k=2,
        )
        == 0.0
    )


def test_graded_ndcg_at_k_rejects_invalid_relevance_scores() -> None:
    with pytest.raises(ValueError, match="between 0 and 2"):
        graded_ndcg_at_k(["doc-1"], {"doc-1": 3}, k=1)


def test_deduplicate_document_ranking_preserves_first_occurrence() -> None:
    ranked_document_ids = [
        "pubmed:101",
        "pubmed:202",
        "pubmed:101",
        "pubmed:303",
        "pubmed:202",
    ]

    assert deduplicate_document_ranking(ranked_document_ids) == [
        "pubmed:101",
        "pubmed:202",
        "pubmed:303",
    ]


def test_deduplicate_document_ranking_handles_empty_input() -> None:
    assert deduplicate_document_ranking([]) == []


from biomedical_rag.schemas.evaluation import RelevanceJudgment


def test_build_relevance_by_query_groups_document_judgments() -> None:
    judgments = [
        RelevanceJudgment(query_id="q1", document_id="pubmed:101", relevance=2),
        RelevanceJudgment(query_id="q1", document_id="pubmed:202", relevance=1),
        RelevanceJudgment(query_id="q1", document_id="pubmed:303", relevance=0),
        RelevanceJudgment(query_id="q2", document_id="pubmed:101", relevance=1),
    ]

    assert build_relevance_by_query(judgments) == {
        "q1": {
            "pubmed:101": 2,
            "pubmed:202": 1,
            "pubmed:303": 0,
        },
        "q2": {
            "pubmed:101": 1,
        },
    }


def test_build_relevance_by_query_rejects_duplicate_judgments() -> None:
    judgments = [
        RelevanceJudgment(query_id="q1", document_id="pubmed:101", relevance=2),
        RelevanceJudgment(query_id="q1", document_id="pubmed:101", relevance=1),
    ]

    with pytest.raises(ValueError, match="Duplicate relevance judgment"):
        build_relevance_by_query(judgments)


def test_build_relevance_by_query_handles_empty_input() -> None:
    assert build_relevance_by_query([]) == {}


def test_evaluate_retrieval_rankings_aggregates_metrics() -> None:
    rankings = {
        "q1": ["pubmed:101", "pubmed:202", "pubmed:303"],
        "q2": ["pubmed:404", "pubmed:505"],
    }
    relevance_by_query = {
        "q1": {
            "pubmed:101": 2,
            "pubmed:202": 1,
            "pubmed:303": 0,
        },
        "q2": {
            "pubmed:404": 0,
            "pubmed:505": 2,
        },
    }

    results = evaluate_retrieval_rankings(rankings, relevance_by_query, k=2)

    assert results["precision_at_k"] == pytest.approx(0.75)
    assert results["recall_at_k"] == pytest.approx(1.0)
    assert results["mrr"] == pytest.approx(0.75)

    q2_ndcg = (3 / math.log2(3)) / 3
    assert results["ndcg_at_k"] == pytest.approx((1.0 + q2_ndcg) / 2)


def test_evaluate_retrieval_rankings_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="at least one query"):
        evaluate_retrieval_rankings({}, {}, k=2)


def test_evaluate_retrieval_rankings_rejects_mismatched_query_ids() -> None:
    rankings = {"q1": ["pubmed:101"]}
    relevance_by_query = {"q2": {"pubmed:101": 2}}

    with pytest.raises(ValueError, match="same query IDs"):
        evaluate_retrieval_rankings(rankings, relevance_by_query, k=2)
