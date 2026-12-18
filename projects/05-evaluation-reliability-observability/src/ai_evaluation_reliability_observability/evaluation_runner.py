from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

from ai_evaluation_reliability_observability.evaluation_dataset import (
    load_evaluation_dataset,
)
from ai_evaluation_reliability_observability.retrieval_metrics import (
    calculate_retrieval_metrics,
)

METRIC_NAMES = (
    "precision_at_k",
    "recall_at_k",
    "context_precision",
    "context_recall",
)


class EvaluationRunError(ValueError):
    """Raised when an evaluation run receives invalid retrieval results."""


def run_retrieval_evaluation(
    dataset_path: str | Path,
    retrieval_results_by_case: Mapping[str, Sequence[str]],
    k: int,
) -> dict[str, Any]:
    """Run deterministic document-level retrieval evaluation.

    Every dataset case must have exactly one retrieval result entry.

    Cases without expected relevant documents are excluded from
    aggregate retrieval metrics and reported separately.

    This runner evaluates supplied retrieval results. It does not
    execute a retrieval system.
    """

    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise EvaluationRunError("'k' must be a positive integer.")

    if not isinstance(retrieval_results_by_case, Mapping):
        raise EvaluationRunError("'retrieval_results_by_case' must be a mapping.")

    dataset = load_evaluation_dataset(dataset_path)

    case_ids = {case["case_id"] for case in dataset["cases"]}

    supplied_case_ids = set(retrieval_results_by_case)

    if any(not isinstance(case_id, str) or not case_id.strip() for case_id in supplied_case_ids):
        raise EvaluationRunError("Retrieval result keys must be non-empty strings.")

    missing_case_ids = case_ids - supplied_case_ids
    unknown_case_ids = supplied_case_ids - case_ids

    if missing_case_ids:
        raise EvaluationRunError(f"Missing retrieval results for cases: {sorted(missing_case_ids)}")

    if unknown_case_ids:
        raise EvaluationRunError(f"Unknown evaluation case IDs: {sorted(unknown_case_ids)}")
    document_ids = {document["document_id"] for document in dataset["documents"]}

    case_results: list[dict[str, Any]] = []
    aggregate_values: dict[str, list[float]] = {metric_name: [] for metric_name in METRIC_NAMES}

    excluded_case_count = 0

    for case in dataset["cases"]:
        case_id = case["case_id"]
        retrieved_ids = retrieval_results_by_case[case_id]
        relevant_ids = case["expected_relevant_document_ids"]

        try:
            metrics = calculate_retrieval_metrics(
                retrieved_ids,
                relevant_ids,
                k,
            )
        except (TypeError, ValueError) as exc:
            raise EvaluationRunError(
                f"Invalid retrieval results for case '{case_id}': {exc}"
            ) from exc

        retrieved_ids = tuple(retrieved_ids)

        unknown_document_ids = set(retrieved_ids) - document_ids

        if unknown_document_ids:
            raise EvaluationRunError(
                f"Case '{case_id}' contains unknown retrieved document IDs: "
                f"{sorted(unknown_document_ids)}"
            )

        exclusion_reason = None

        if relevant_ids:
            case_metrics = metrics

            for metric_name, metric_value in metrics.items():
                if metric_value is not None:
                    aggregate_values[metric_name].append(metric_value)
        else:
            case_metrics = {metric_name: None for metric_name in METRIC_NAMES}
            exclusion_reason = "no_expected_relevant_documents"
            excluded_case_count += 1

        case_results.append(
            {
                "case_id": case_id,
                "category": case["category"],
                "expected_behavior": case["expected_behavior"],
                "retrieved_document_ids": list(retrieved_ids),
                "metrics": case_metrics,
                "exclusion_reason": exclusion_reason,
            }
        )

    aggregate_metrics = {
        metric_name: {
            "mean": (fmean(values) if values else None),
            "evaluated_case_count": len(values),
        }
        for metric_name, values in aggregate_values.items()
    }

    evaluated_case_count = len(dataset["cases"]) - excluded_case_count

    return {
        "dataset_id": dataset["dataset_id"],
        "dataset_version": dataset["dataset_version"],
        "k": k,
        "metric_scope": (
            "Deterministic binary document-level relevance. "
            "These metrics are not semantic or claim-level evaluations."
        ),
        "summary": {
            "total_cases": len(dataset["cases"]),
            "evaluated_case_count": evaluated_case_count,
            "excluded_case_count": excluded_case_count,
        },
        "aggregate_metrics": aggregate_metrics,
        "case_results": case_results,
    }
