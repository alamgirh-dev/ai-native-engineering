from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ai_evaluation_reliability_observability.evaluation_dataset import (
    load_evaluation_dataset,
)
from ai_evaluation_reliability_observability.evaluation_report import (
    write_evaluation_report,
)
from ai_evaluation_reliability_observability.evaluation_runner import (
    run_retrieval_evaluation,
)


class EvaluationPipelineError(ValueError):
    """Raised when the end-to-end evaluation pipeline fails."""


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    """Read a UTF-8 JSON object from disk."""

    try:
        content = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise EvaluationPipelineError(f"Unable to read {label}: {path}") from exc

    try:
        payload = json.loads(content)
    except json.JSONDecodeError as exc:
        raise EvaluationPipelineError(f"Invalid JSON in {label}: {path}") from exc

    if not isinstance(payload, dict):
        raise EvaluationPipelineError(f"{label} must contain a JSON object.")

    return payload


def run_baseline_evaluation(
    dataset_path: str | Path,
    fixture_path: str | Path,
    report_path: str | Path,
) -> dict[str, Any]:
    """Execute and persist a reproducible synthetic retrieval evaluation."""

    dataset_location = Path(dataset_path)
    fixture_location = Path(fixture_path)

    dataset = load_evaluation_dataset(dataset_location)
    fixture = _read_json_object(
        fixture_location,
        "retrieval fixture",
    )

    required_fields = {
        "fixture_id",
        "fixture_version",
        "dataset_id",
        "dataset_version",
        "data_origin",
        "retrieval_configuration",
        "retrieval_results_by_case",
    }

    missing_fields = sorted(required_fields - fixture.keys())

    if missing_fields:
        raise EvaluationPipelineError(
            f"Retrieval fixture is missing required fields: {missing_fields}"
        )

    if fixture["dataset_id"] != dataset["dataset_id"]:
        raise EvaluationPipelineError("Fixture dataset_id does not match the evaluation dataset.")

    if fixture["dataset_version"] != dataset["dataset_version"]:
        raise EvaluationPipelineError(
            "Fixture dataset_version does not match the evaluation dataset."
        )

    if fixture["data_origin"] != "synthetic":
        raise EvaluationPipelineError("This baseline pipeline accepts synthetic fixtures only.")

    configuration = fixture["retrieval_configuration"]

    if not isinstance(configuration, dict):
        raise EvaluationPipelineError("retrieval_configuration must be a JSON object.")

    k = configuration.get("k")

    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise EvaluationPipelineError(
            "Fixture retrieval configuration requires a positive integer k."
        )

    if not isinstance(fixture["fixture_id"], str) or not fixture["fixture_id"].strip():
        raise EvaluationPipelineError("fixture_id must be a non-empty string.")

    if not isinstance(fixture["fixture_version"], str) or not fixture["fixture_version"].strip():
        raise EvaluationPipelineError("fixture_version must be a non-empty string.")

    description = configuration.get("description")

    if not isinstance(description, str) or not description.strip():
        raise EvaluationPipelineError(
            "Retrieval configuration description must be a non-empty string."
        )

    retrieval_results = fixture["retrieval_results_by_case"]

    if not isinstance(retrieval_results, dict):
        raise EvaluationPipelineError("retrieval_results_by_case must be a JSON object.")

    evaluation_result = run_retrieval_evaluation(
        dataset_path=dataset_location,
        retrieval_results_by_case=retrieval_results,
        k=k,
    )

    report = {
        **evaluation_result,
        "evaluation_type": "synthetic_baseline",
        "fixture_id": fixture["fixture_id"],
        "fixture_version": fixture["fixture_version"],
        "data_origin": fixture["data_origin"],
        "retrieval_configuration": configuration,
        "limitations": fixture.get("limitations", []),
    }

    written_path = write_evaluation_report(
        report,
        report_path,
    )

    return {
        "report_path": str(written_path),
        "report": report,
    }
