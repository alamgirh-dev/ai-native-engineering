from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class EvaluationDatasetError(ValueError):
    """Raised when an evaluation dataset is invalid."""


def _require_non_empty_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EvaluationDatasetError(f"'{field}' must be a non-empty string.")

    return value


def _require_string_list(value: Any, field: str) -> list[str]:
    if not isinstance(value, list):
        raise EvaluationDatasetError(f"'{field}' must be a list.")

    result: list[str] = []

    for index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise EvaluationDatasetError(f"'{field}[{index}]' must be a non-empty string.")

        result.append(item)

    if len(result) != len(set(result)):
        raise EvaluationDatasetError(f"'{field}' contains duplicate values.")

    return result


def load_evaluation_dataset(
    path: str | Path,
) -> dict[str, Any]:
    """Load and validate a JSON evaluation dataset."""

    dataset_path = Path(path)

    try:
        raw_content = dataset_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise EvaluationDatasetError(f"Unable to read dataset: {dataset_path}") from exc

    try:
        payload = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise EvaluationDatasetError(
            f"Invalid JSON at line {exc.lineno}, column {exc.colno}."
        ) from exc

    if not isinstance(payload, dict):
        raise EvaluationDatasetError("Dataset root must be a JSON object.")

    _require_non_empty_string(
        payload.get("dataset_id"),
        "dataset_id",
    )
    _require_non_empty_string(
        payload.get("dataset_version"),
        "dataset_version",
    )

    documents = payload.get("documents")
    cases = payload.get("cases")

    if not isinstance(documents, list) or not documents:
        raise EvaluationDatasetError("'documents' must be a non-empty list.")

    if not isinstance(cases, list) or not cases:
        raise EvaluationDatasetError("'cases' must be a non-empty list.")

    document_ids: set[str] = set()

    for index, document in enumerate(documents):
        context = f"documents[{index}]"

        if not isinstance(document, dict):
            raise EvaluationDatasetError(f"'{context}' must be a JSON object.")

        document_id = _require_non_empty_string(
            document.get("document_id"),
            f"{context}.document_id",
        )

        _require_non_empty_string(
            document.get("text"),
            f"{context}.text",
        )

        if document_id in document_ids:
            raise EvaluationDatasetError(f"Duplicate document ID: {document_id}")

        document_ids.add(document_id)

    case_ids: set[str] = set()

    for index, case in enumerate(cases):
        context = f"cases[{index}]"

        if not isinstance(case, dict):
            raise EvaluationDatasetError(f"'{context}' must be a JSON object.")

        case_id = _require_non_empty_string(
            case.get("case_id"),
            f"{context}.case_id",
        )

        if case_id in case_ids:
            raise EvaluationDatasetError(f"Duplicate case ID: {case_id}")

        case_ids.add(case_id)

        _require_non_empty_string(
            case.get("question"),
            f"{context}.question",
        )

        _require_non_empty_string(
            case.get("reference_answer"),
            f"{context}.reference_answer",
        )

        relevant_ids = _require_string_list(
            case.get("expected_relevant_document_ids"),
            f"{context}.expected_relevant_document_ids",
        )

        citation_ids = _require_string_list(
            case.get("expected_citation_document_ids"),
            f"{context}.expected_citation_document_ids",
        )

        unknown_relevant_ids = set(relevant_ids) - document_ids

        if unknown_relevant_ids:
            raise EvaluationDatasetError(
                f"{context} references unknown relevant documents: {sorted(unknown_relevant_ids)}"
            )

        unknown_citation_ids = set(citation_ids) - document_ids

        if unknown_citation_ids:
            raise EvaluationDatasetError(
                f"{context} references unknown citation documents: {sorted(unknown_citation_ids)}"
            )

        if not set(citation_ids).issubset(set(relevant_ids)):
            raise EvaluationDatasetError(
                f"{context} contains citations outside expected relevant documents."
            )

        expected_behavior = case.get("expected_behavior")

        if not isinstance(expected_behavior, str) or expected_behavior not in {
            "answer",
            "abstain",
        }:
            raise EvaluationDatasetError(
                f"{context}.expected_behavior must be 'answer' or 'abstain'."
            )
    return payload
