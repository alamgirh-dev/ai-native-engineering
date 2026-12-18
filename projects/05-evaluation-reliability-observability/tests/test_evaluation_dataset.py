import json
from pathlib import Path
from typing import Any

import pytest

from ai_evaluation_reliability_observability.evaluation_dataset import (
    EvaluationDatasetError,
    load_evaluation_dataset,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = PROJECT_ROOT / "data" / "evaluation" / "rag_test_cases.json"


def _load_payload() -> dict[str, Any]:
    return json.loads(DATASET_PATH.read_text(encoding="utf-8"))


def _write_dataset(
    tmp_path: Path,
    payload: dict[str, Any],
) -> Path:
    dataset_path = tmp_path / "dataset.json"

    dataset_path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    return dataset_path


def test_loads_valid_evaluation_dataset() -> None:
    dataset = load_evaluation_dataset(DATASET_PATH)

    assert dataset["dataset_id"] == "phase5-rag-baseline-v1"
    assert len(dataset["documents"]) == 4
    assert len(dataset["cases"]) == 4


def test_rejects_missing_dataset_file(
    tmp_path: Path,
) -> None:
    missing_path = tmp_path / "missing.json"

    with pytest.raises(EvaluationDatasetError, match="Unable to read dataset"):
        load_evaluation_dataset(missing_path)


def test_rejects_invalid_json(
    tmp_path: Path,
) -> None:
    invalid_path = tmp_path / "invalid.json"
    invalid_path.write_text("{ invalid json", encoding="utf-8")

    with pytest.raises(EvaluationDatasetError, match="Invalid JSON"):
        load_evaluation_dataset(invalid_path)


def test_rejects_duplicate_document_ids(
    tmp_path: Path,
) -> None:
    payload = _load_payload()
    payload["documents"].append(payload["documents"][0].copy())

    dataset_path = _write_dataset(tmp_path, payload)

    with pytest.raises(EvaluationDatasetError, match="Duplicate document ID"):
        load_evaluation_dataset(dataset_path)


def test_rejects_duplicate_case_ids(
    tmp_path: Path,
) -> None:
    payload = _load_payload()
    payload["cases"].append(payload["cases"][0].copy())

    dataset_path = _write_dataset(tmp_path, payload)

    with pytest.raises(EvaluationDatasetError, match="Duplicate case ID"):
        load_evaluation_dataset(dataset_path)


def test_rejects_unknown_relevant_document(
    tmp_path: Path,
) -> None:
    payload = _load_payload()
    payload["cases"][0]["expected_relevant_document_ids"] = ["DOC-UNKNOWN"]
    payload["cases"][0]["expected_citation_document_ids"] = []

    dataset_path = _write_dataset(tmp_path, payload)

    with pytest.raises(
        EvaluationDatasetError,
        match="unknown relevant documents",
    ):
        load_evaluation_dataset(dataset_path)


def test_rejects_unknown_citation_document(
    tmp_path: Path,
) -> None:
    payload = _load_payload()
    payload["cases"][0]["expected_citation_document_ids"] = ["DOC-UNKNOWN"]

    dataset_path = _write_dataset(tmp_path, payload)

    with pytest.raises(
        EvaluationDatasetError,
        match="unknown citation documents",
    ):
        load_evaluation_dataset(dataset_path)


def test_rejects_citation_outside_relevant_documents(
    tmp_path: Path,
) -> None:
    payload = _load_payload()
    payload["cases"][0]["expected_citation_document_ids"] = ["DOC-002"]

    dataset_path = _write_dataset(tmp_path, payload)

    with pytest.raises(
        EvaluationDatasetError,
        match="citations outside expected relevant documents",
    ):
        load_evaluation_dataset(dataset_path)


def test_rejects_invalid_expected_behavior(
    tmp_path: Path,
) -> None:
    payload = _load_payload()
    payload["cases"][0]["expected_behavior"] = "unknown"

    dataset_path = _write_dataset(tmp_path, payload)

    with pytest.raises(
        EvaluationDatasetError,
        match="expected_behavior",
    ):
        load_evaluation_dataset(dataset_path)
