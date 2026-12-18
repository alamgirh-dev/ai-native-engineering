from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any


class PromptModelRegressionError(ValueError):
    """Raised when regression evaluation reports are invalid."""


def _read_report(path: str | Path, label: str) -> dict[str, Any]:
    report_path = Path(path)

    try:
        content = report_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise PromptModelRegressionError(f"Unable to read {label} report: {report_path}") from exc

    try:
        report = json.loads(content)
    except json.JSONDecodeError as exc:
        raise PromptModelRegressionError(
            f"Invalid JSON in {label} report: line {exc.lineno}, column {exc.colno}."
        ) from exc

    if not isinstance(report, dict):
        raise PromptModelRegressionError(f"{label} report must contain a JSON object.")

    return report


def _require_mapping(
    value: Any,
    field: str,
    label: str,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise PromptModelRegressionError(f"{label} report field '{field}' must be a JSON object.")

    return value


def _require_text(
    value: Any,
    field: str,
    label: str,
) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PromptModelRegressionError(
            f"{label} report field '{field}' must be a non-empty string."
        )

    return value


def _require_string_list(
    value: Any,
    field: str,
    label: str,
) -> list[str]:
    if not isinstance(value, list):
        raise PromptModelRegressionError(f"{label} report field '{field}' must be a list.")

    if any(not isinstance(item, str) or not item.strip() for item in value):
        raise PromptModelRegressionError(
            f"{label} report field '{field}' must contain non-empty strings."
        )

    if len(value) != len(set(value)):
        raise PromptModelRegressionError(f"{label} report field '{field}' contains duplicates.")

    return value


def _validate_report(
    report: dict[str, Any],
    label: str,
) -> dict[str, Any]:
    metadata = _require_mapping(
        report.get("dataset_metadata"),
        "dataset_metadata",
        label,
    )

    dataset_id = _require_text(
        metadata.get("dataset_id"),
        "dataset_metadata.dataset_id",
        label,
    )

    dataset_version = _require_text(
        metadata.get("dataset_version"),
        "dataset_metadata.dataset_version",
        label,
    )

    summary = _require_mapping(
        report.get("summary"),
        "summary",
        label,
    )

    metric_names = _require_string_list(
        report.get("metric_names"),
        "metric_names",
        label,
    )

    custom_metric_names = _require_string_list(
        report.get("custom_metric_names", []),
        "custom_metric_names",
        label,
    )

    case_results = report.get("case_results")

    if not isinstance(case_results, list) or not case_results:
        raise PromptModelRegressionError(f"{label} report must contain non-empty case_results.")

    cases_by_id: dict[str, dict[str, Any]] = {}

    for index, case in enumerate(case_results):
        if not isinstance(case, dict):
            raise PromptModelRegressionError(
                f"{label} case_results[{index}] must be a JSON object."
            )

        case_id = _require_text(
            case.get("case_id"),
            f"case_results[{index}].case_id",
            label,
        )

        if case_id in cases_by_id:
            raise PromptModelRegressionError(
                f"{label} report contains duplicate case ID: {case_id}"
            )

        cases_by_id[case_id] = case

    return {
        "dataset_id": dataset_id,
        "dataset_version": dataset_version,
        "dataset_metadata": metadata,
        "models": report.get("models"),
        "summary": summary,
        "metric_names": metric_names,
        "custom_metric_names": custom_metric_names,
        "cases_by_id": cases_by_id,
    }


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _compare_scalar(
    baseline: Any,
    candidate: Any,
) -> dict[str, Any]:
    if _is_finite_number(baseline) and _is_finite_number(candidate):
        baseline_value = float(baseline)
        candidate_value = float(candidate)

        return {
            "status": "compared",
            "baseline": baseline_value,
            "candidate": candidate_value,
            "delta": candidate_value - baseline_value,
        }

    if isinstance(baseline, bool) and isinstance(candidate, bool):
        return {
            "status": "compared",
            "baseline": baseline,
            "candidate": candidate,
            "changed": baseline != candidate,
        }

    return {
        "status": "not_comparable",
        "baseline": baseline,
        "candidate": candidate,
        "delta": None,
    }


def _flatten_evaluation_values(
    value: Any,
    prefix: str = "",
) -> dict[str, Any]:
    flattened: dict[str, Any] = {}

    if isinstance(value, Mapping):
        for key, item in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)

            flattened.update(_flatten_evaluation_values(item, name))

    elif isinstance(value, bool) or _is_finite_number(value):
        if prefix:
            flattened[prefix] = value

    return flattened


def _identity_comparison(
    baseline: Any,
    candidate: Any,
) -> dict[str, Any]:
    if baseline is None or candidate is None:
        return {
            "status": "unavailable",
            "baseline": baseline,
            "candidate": candidate,
        }

    return {
        "status": "unchanged" if baseline == candidate else "changed",
        "baseline": baseline,
        "candidate": candidate,
    }


def _build_case_comparisons(
    baseline_cases: dict[str, dict[str, Any]],
    candidate_cases: dict[str, dict[str, Any]],
    case_ids: list[str],
) -> list[dict[str, Any]]:
    comparisons: list[dict[str, Any]] = []

    for case_id in case_ids:
        baseline_values = _flatten_evaluation_values(baseline_cases[case_id])

        candidate_values = _flatten_evaluation_values(candidate_cases[case_id])

        field_names = sorted(set(baseline_values) | set(candidate_values))

        field_comparisons = {
            field: _compare_scalar(
                baseline_values.get(field),
                candidate_values.get(field),
            )
            for field in field_names
        }

        comparisons.append(
            {
                "case_id": case_id,
                "field_comparisons": field_comparisons,
            }
        )

    return comparisons


def compare_prompt_model_regression(
    baseline_report_path: str | Path,
    candidate_report_path: str | Path,
    *,
    output_path: str | Path = "reports/prompt_model_regression_report.json",
) -> dict[str, Any]:
    """Compare two LLM answer evaluation reports."""

    baseline_report = _read_report(
        baseline_report_path,
        "Baseline",
    )

    candidate_report = _read_report(
        candidate_report_path,
        "Candidate",
    )

    baseline = _validate_report(
        baseline_report,
        "Baseline",
    )

    candidate = _validate_report(
        candidate_report,
        "Candidate",
    )

    if baseline["dataset_id"] != candidate["dataset_id"]:
        raise PromptModelRegressionError("Baseline and candidate dataset_id values do not match.")

    if baseline["dataset_version"] != candidate["dataset_version"]:
        raise PromptModelRegressionError(
            "Baseline and candidate dataset_version values do not match."
        )

    baseline_cases = baseline["cases_by_id"]
    candidate_cases = candidate["cases_by_id"]

    baseline_case_ids = set(baseline_cases)
    candidate_case_ids = set(candidate_cases)

    if baseline_case_ids != candidate_case_ids:
        missing = sorted(baseline_case_ids - candidate_case_ids)
        unknown = sorted(candidate_case_ids - baseline_case_ids)

        raise PromptModelRegressionError(
            f"Baseline and candidate case coverage mismatch. Missing: {missing}; unknown: {unknown}"
        )

    case_ids = sorted(baseline_case_ids)

    metric_names = sorted(
        set(baseline["metric_names"])
        | set(baseline["custom_metric_names"])
        | set(candidate["metric_names"])
        | set(candidate["custom_metric_names"])
    )

    metric_comparisons = {
        metric: _compare_scalar(
            baseline["summary"].get(metric),
            candidate["summary"].get(metric),
        )
        for metric in metric_names
    }

    baseline_metadata = baseline["dataset_metadata"]
    candidate_metadata = candidate["dataset_metadata"]

    baseline_models = baseline["models"]
    candidate_models = candidate["models"]

    identity_comparisons = {
        "generation_model": _identity_comparison(
            baseline_models.get("generation") if isinstance(baseline_models, dict) else None,
            candidate_models.get("generation") if isinstance(candidate_models, dict) else None,
        ),
        "embedding_model": _identity_comparison(
            baseline_models.get("embedding") if isinstance(baseline_models, dict) else None,
            candidate_models.get("embedding") if isinstance(candidate_models, dict) else None,
        ),
        "retrieval_fixture": _identity_comparison(
            baseline_metadata.get("retrieval_fixture"),
            candidate_metadata.get("retrieval_fixture"),
        ),
        "answer_fixture": _identity_comparison(
            baseline_metadata.get("answer_fixture"),
            candidate_metadata.get("answer_fixture"),
        ),
    }

    case_comparisons = _build_case_comparisons(
        baseline_cases,
        candidate_cases,
        case_ids,
    )

    not_comparable_metrics = [
        name for name, result in metric_comparisons.items() if result["status"] != "compared"
    ]

    limitations = [
        "This comparison requires the same dataset ID, dataset version, and case IDs.",
        "Metric deltas are descriptive; no regression pass/fail threshold is configured.",
        "Prompt identity or prompt version is not recorded in the source evaluation report schema.",
        (
            "Answer fixture identity is reported but does not independently "
            "establish which prompt produced an answer."
        ),
        "Model identity describes the evaluator models recorded in the LLM evaluation report.",
        "A metric with a missing or non-finite value is marked not_comparable.",
    ]

    result = {
        "evaluation_type": "prompt_model_regression_comparison",
        "comparison_status": "completed",
        "dataset": {
            "dataset_id": baseline["dataset_id"],
            "dataset_version": baseline["dataset_version"],
            "case_count": len(case_ids),
        },
        "baseline_report_path": str(Path(baseline_report_path)),
        "candidate_report_path": str(Path(candidate_report_path)),
        "identity_comparisons": identity_comparisons,
        "summary_metric_comparisons": metric_comparisons,
        "case_comparisons": case_comparisons,
        "not_comparable_metrics": not_comparable_metrics,
        "regression_verdict": "not_assessed",
        "limitations": limitations,
    }

    destination = Path(output_path).expanduser()
    result["report_path"] = str(destination)

    try:
        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        serialized = json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )

        destination.write_text(
            serialized + "\n",
            encoding="utf-8",
            newline="\n",
        )

    except (OSError, TypeError, ValueError) as exc:
        raise PromptModelRegressionError(
            f"Unable to write regression report: {destination}"
        ) from exc

    return result
