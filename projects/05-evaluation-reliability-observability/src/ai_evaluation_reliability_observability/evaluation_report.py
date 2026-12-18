from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

REQUIRED_REPORT_FIELDS = {
    "dataset_id",
    "dataset_version",
    "k",
    "metric_scope",
    "summary",
    "aggregate_metrics",
    "case_results",
}


class EvaluationReportError(ValueError):
    """Raised when an evaluation report cannot be created."""


def write_evaluation_report(
    report: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    """Serialize an evaluation result into a deterministic JSON report."""

    if not isinstance(report, Mapping):
        raise EvaluationReportError("Evaluation report must be a mapping.")

    missing_fields = sorted(field for field in REQUIRED_REPORT_FIELDS if field not in report)

    if missing_fields:
        raise EvaluationReportError(
            f"Evaluation report is missing required fields: {missing_fields}"
        )

    destination = Path(output_path)

    try:
        serialized = json.dumps(
            dict(report),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise EvaluationReportError(
            "Evaluation report contains non-JSON-compatible values."
        ) from exc

    serialized += "\n"

    if destination.exists() and not destination.is_file():
        raise EvaluationReportError(f"Report destination is not a file: {destination}")

    try:
        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        destination.write_text(
            serialized,
            encoding="utf-8",
            newline="\n",
        )

    except OSError as exc:
        raise EvaluationReportError(f"Unable to write evaluation report: {destination}") from exc

    return destination
