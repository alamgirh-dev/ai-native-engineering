from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ai_evaluation_reliability_observability.evaluation_dataset import (
    EvaluationDatasetError,
    load_evaluation_dataset,
)


class AnswerEvaluationDatasetError(ValueError):
    """Raised when answer evaluation inputs are invalid."""


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    """Read a UTF-8 JSON object from disk."""

    try:
        content = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise AnswerEvaluationDatasetError(f"Unable to read {label}: {path}") from exc

    try:
        payload = json.loads(content)
    except json.JSONDecodeError as exc:
        raise AnswerEvaluationDatasetError(
            f"Invalid JSON in {label}: line {exc.lineno}, column {exc.colno}."
        ) from exc

    if not isinstance(payload, dict):
        raise AnswerEvaluationDatasetError(f"{label} must contain a JSON object.")

    return payload


def _require_non_empty_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AnswerEvaluationDatasetError(f"'{field}' must be a non-empty string.")

    return value


def _require_string_list(
    value: Any,
    field: str,
    *,
    allow_duplicates: bool = False,
) -> list[str]:
    if not isinstance(value, list):
        raise AnswerEvaluationDatasetError(f"'{field}' must be a list.")

    result: list[str] = []

    for index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise AnswerEvaluationDatasetError(f"'{field}[{index}]' must be a non-empty string.")

        result.append(item)

    if not allow_duplicates and len(result) != len(set(result)):
        raise AnswerEvaluationDatasetError(f"'{field}' contains duplicate values.")

    return result


_CITATION_MARKER_PATTERN = re.compile(r"\[([A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)+)\]")


def _extract_citation_document_ids(answer: str) -> list[str]:
    """Extract ordered citation IDs from bracketed answer markers."""

    return _CITATION_MARKER_PATTERN.findall(answer)


def _validate_fixture_identity(
    fixture: dict[str, Any],
    label: str,
    dataset: dict[str, Any],
) -> None:
    required_fields = {
        "fixture_id",
        "fixture_version",
        "dataset_id",
        "dataset_version",
        "data_origin",
    }

    missing_fields = sorted(required_fields - fixture.keys())

    if missing_fields:
        raise AnswerEvaluationDatasetError(f"{label} is missing required fields: {missing_fields}")

    for field in required_fields:
        _require_non_empty_string(
            fixture[field],
            f"{label}.{field}",
        )

    if fixture["dataset_id"] != dataset["dataset_id"]:
        raise AnswerEvaluationDatasetError(
            f"{label} dataset_id does not match the evaluation dataset."
        )

    if fixture["dataset_version"] != dataset["dataset_version"]:
        raise AnswerEvaluationDatasetError(
            f"{label} dataset_version does not match the evaluation dataset."
        )

    if fixture["data_origin"] != "synthetic":
        raise AnswerEvaluationDatasetError(f"{label} must use synthetic data for this baseline.")


def _validate_case_coverage(
    expected_case_ids: set[str],
    actual_case_ids: set[str],
    label: str,
) -> None:
    missing = sorted(expected_case_ids - actual_case_ids)
    unknown = sorted(actual_case_ids - expected_case_ids)

    if missing or unknown:
        raise AnswerEvaluationDatasetError(
            f"{label} case coverage mismatch. Missing: {missing}; unknown: {unknown}"
        )


def load_answer_evaluation_dataset(
    dataset_path: str | Path,
    retrieval_fixture_path: str | Path,
    answer_fixture_path: str | Path,
) -> dict[str, Any]:
    """Assemble validated dataset, retrieval and answer records."""

    try:
        dataset = load_evaluation_dataset(dataset_path)
    except EvaluationDatasetError as exc:
        raise AnswerEvaluationDatasetError(f"Invalid evaluation dataset: {exc}") from exc
    retrieval_fixture = _read_json_object(
        Path(retrieval_fixture_path),
        "retrieval fixture",
    )

    answer_fixture = _read_json_object(
        Path(answer_fixture_path),
        "answer fixture",
    )

    _validate_fixture_identity(
        retrieval_fixture,
        "Retrieval fixture",
        dataset,
    )

    _validate_fixture_identity(
        answer_fixture,
        "Answer fixture",
        dataset,
    )

    required_retrieval_fields = {
        "retrieval_configuration",
        "retrieval_results_by_case",
    }

    missing_retrieval_fields = sorted(required_retrieval_fields - retrieval_fixture.keys())

    if missing_retrieval_fields:
        raise AnswerEvaluationDatasetError(
            f"Retrieval fixture is missing required fields: {missing_retrieval_fields}"
        )

    required_answer_fields = {
        "answer_origin",
        "answer_results_by_case",
    }

    missing_answer_fields = sorted(required_answer_fields - answer_fixture.keys())

    if missing_answer_fields:
        raise AnswerEvaluationDatasetError(
            f"Answer fixture is missing required fields: {missing_answer_fields}"
        )

    answer_origin = _require_non_empty_string(
        answer_fixture["answer_origin"],
        "answer_fixture.answer_origin",
    )

    configuration = retrieval_fixture["retrieval_configuration"]

    if not isinstance(configuration, dict):
        raise AnswerEvaluationDatasetError("retrieval_configuration must be a JSON object.")

    k = configuration.get("k")

    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise AnswerEvaluationDatasetError("Retrieval configuration requires a positive integer k.")

    _require_non_empty_string(
        configuration.get("description"),
        "retrieval_configuration.description",
    )

    retrieval_results = retrieval_fixture["retrieval_results_by_case"]
    answer_results = answer_fixture["answer_results_by_case"]

    if not isinstance(retrieval_results, dict):
        raise AnswerEvaluationDatasetError("retrieval_results_by_case must be a JSON object.")

    if not isinstance(answer_results, dict):
        raise AnswerEvaluationDatasetError("answer_results_by_case must be a JSON object.")

    expected_case_ids = {case["case_id"] for case in dataset["cases"]}

    _validate_case_coverage(
        expected_case_ids,
        set(retrieval_results),
        "Retrieval fixture",
    )

    _validate_case_coverage(
        expected_case_ids,
        set(answer_results),
        "Answer fixture",
    )

    documents_by_id = {document["document_id"]: document for document in dataset["documents"]}

    case_results: list[dict[str, Any]] = []

    for case in dataset["cases"]:
        case_id = case["case_id"]

        retrieved_ids = _require_string_list(
            retrieval_results[case_id],
            f"retrieval_results_by_case.{case_id}",
        )

        unknown_retrieved_ids = set(retrieved_ids) - set(documents_by_id)

        if unknown_retrieved_ids:
            raise AnswerEvaluationDatasetError(
                f"{case_id} contains unknown retrieved document IDs: "
                f"{sorted(unknown_retrieved_ids)}"
            )

        answer_result = answer_results[case_id]

        if not isinstance(answer_result, dict):
            raise AnswerEvaluationDatasetError(
                f"answer_results_by_case.{case_id} must be a JSON object."
            )

        required_case_fields = {
            "generated_answer",
            "citation_document_ids",
            "answer_behavior",
        }

        missing_case_fields = sorted(required_case_fields - answer_result.keys())

        if missing_case_fields:
            raise AnswerEvaluationDatasetError(
                f"{case_id} answer result is missing fields: {missing_case_fields}"
            )

        generated_answer = answer_result["generated_answer"]

        if not isinstance(generated_answer, str):
            raise AnswerEvaluationDatasetError(f"{case_id}.generated_answer must be a string.")

        actual_behavior = answer_result["answer_behavior"]

        if not isinstance(actual_behavior, str) or actual_behavior not in {
            "answer",
            "abstain",
        }:
            raise AnswerEvaluationDatasetError(
                f"{case_id}.answer_behavior must be 'answer' or 'abstain'."
            )

        fixture_citations = _require_string_list(
            answer_result["citation_document_ids"],
            f"{case_id}.citation_document_ids",
            allow_duplicates=True,
        )

        actual_citations = _extract_citation_document_ids(generated_answer)

        retrieved_contexts = [
            {
                "document_id": document_id,
                "text": documents_by_id[document_id]["text"],
            }
            for document_id in retrieved_ids
        ]

        case_results.append(
            {
                "case_id": case_id,
                "question": case["question"],
                "reference_answer": case["reference_answer"],
                "expected_relevant_document_ids": case["expected_relevant_document_ids"],
                "expected_behavior": case["expected_behavior"],
                "expected_citation_document_ids": case["expected_citation_document_ids"],
                "retrieved_document_ids": retrieved_ids,
                "retrieved_contexts": retrieved_contexts,
                "generated_answer": generated_answer,
                "fixture_citation_document_ids": fixture_citations,
                "actual_citation_document_ids": actual_citations,
                "actual_behavior": actual_behavior,
            }
        )

    return {
        "dataset_id": dataset["dataset_id"],
        "dataset_version": dataset["dataset_version"],
        "data_origin": "synthetic",
        "retrieval_fixture": {
            "fixture_id": retrieval_fixture["fixture_id"],
            "fixture_version": retrieval_fixture["fixture_version"],
            "retrieval_configuration": configuration,
        },
        "answer_fixture": {
            "fixture_id": answer_fixture["fixture_id"],
            "fixture_version": answer_fixture["fixture_version"],
            "answer_origin": answer_origin,
        },
        "case_results": case_results,
        "limitations": {
            "dataset": dataset.get("limitations", []),
            "retrieval_fixture": retrieval_fixture.get("limitations", []),
            "answer_fixture": answer_fixture.get("limitations", []),
        },
    }
