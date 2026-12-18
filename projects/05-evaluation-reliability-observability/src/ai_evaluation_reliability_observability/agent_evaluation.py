from __future__ import annotations

import json
from pathlib import Path
from statistics import fmean
from typing import Any

AGENT_METRIC_NAMES = (
    "task_success_rate",
    "tool_call_accuracy",
    "workflow_completion_rate",
)


class AgentEvaluationError(ValueError):
    """Raised when agent evaluation data is invalid."""


def _require_non_empty_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AgentEvaluationError(f"'{field}' must be a non-empty string.")

    return value.strip()


def _require_json_value(value: Any, field: str) -> Any:
    try:
        json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise AgentEvaluationError(f"'{field}' must contain a valid JSON value.") from exc

    return value


def _normalize_tool_calls(
    value: Any,
    field: str,
) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise AgentEvaluationError(f"'{field}' must be a list.")

    normalized: list[dict[str, Any]] = []

    for index, call in enumerate(value):
        item_field = f"{field}[{index}]"

        if not isinstance(call, dict):
            raise AgentEvaluationError(f"'{item_field}' must be a JSON object.")

        tool_name = _require_non_empty_string(
            call.get("tool_name"),
            f"{item_field}.tool_name",
        )

        arguments = call.get("arguments")

        if not isinstance(arguments, dict):
            raise AgentEvaluationError(f"'{item_field}.arguments' must be a JSON object.")

        _require_json_value(
            arguments,
            f"{item_field}.arguments",
        )

        normalized.append(
            {
                "tool_name": tool_name,
                "arguments": arguments,
            }
        )

    return normalized


def _normalize_workflow_steps(
    value: Any,
    field: str,
) -> list[str]:
    if not isinstance(value, list):
        raise AgentEvaluationError(f"'{field}' must be a list.")

    steps: list[str] = []

    for index, step in enumerate(value):
        steps.append(
            _require_non_empty_string(
                step,
                f"{field}[{index}]",
            )
        )

    return steps


def _load_agent_dataset(path: str | Path) -> dict[str, Any]:
    dataset_path = Path(path)

    try:
        content = dataset_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise AgentEvaluationError(
            f"Unable to read agent evaluation dataset: {dataset_path}"
        ) from exc

    try:
        dataset = json.loads(content)
    except json.JSONDecodeError as exc:
        raise AgentEvaluationError(
            f"Invalid JSON at line {exc.lineno}, column {exc.colno}."
        ) from exc

    if not isinstance(dataset, dict):
        raise AgentEvaluationError("Agent evaluation dataset root must be a JSON object.")

    _require_non_empty_string(
        dataset.get("dataset_id"),
        "dataset_id",
    )

    _require_non_empty_string(
        dataset.get("dataset_version"),
        "dataset_version",
    )

    _require_non_empty_string(
        dataset.get("data_origin"),
        "data_origin",
    )

    cases = dataset.get("cases")

    if not isinstance(cases, list) or not cases:
        raise AgentEvaluationError("'cases' must be a non-empty list.")

    return dataset


def evaluate_agent_runs(
    dataset_path: str | Path,
    *,
    output_path: str | Path = "reports/agent_evaluation_report.json",
) -> dict[str, Any]:
    """Evaluate task success, tool-call accuracy and workflow completion."""

    dataset = _load_agent_dataset(dataset_path)

    case_results: list[dict[str, Any]] = []
    seen_case_ids: set[str] = set()

    for index, case in enumerate(dataset["cases"]):
        case_field = f"cases[{index}]"

        if not isinstance(case, dict):
            raise AgentEvaluationError(f"'{case_field}' must be a JSON object.")

        case_id = _require_non_empty_string(
            case.get("case_id"),
            f"{case_field}.case_id",
        )

        if case_id in seen_case_ids:
            raise AgentEvaluationError(f"Duplicate agent evaluation case ID: {case_id}")

        seen_case_ids.add(case_id)

        task = _require_non_empty_string(
            case.get("task"),
            f"{case_field}.task",
        )

        if "expected_result" not in case:
            raise AgentEvaluationError(f"{case_field}.expected_result is required.")

        if "actual_result" not in case:
            raise AgentEvaluationError(f"{case_field}.actual_result is required.")

        expected_result = _require_json_value(
            case["expected_result"],
            f"{case_field}.expected_result",
        )

        actual_result = _require_json_value(
            case["actual_result"],
            f"{case_field}.actual_result",
        )

        expected_tool_calls = _normalize_tool_calls(
            case.get("expected_tool_calls"),
            f"{case_field}.expected_tool_calls",
        )

        actual_tool_calls = _normalize_tool_calls(
            case.get("actual_tool_calls"),
            f"{case_field}.actual_tool_calls",
        )

        expected_steps = _normalize_workflow_steps(
            case.get("expected_workflow_steps"),
            f"{case_field}.expected_workflow_steps",
        )

        if not expected_steps:
            raise AgentEvaluationError(f"{case_field}.expected_workflow_steps cannot be empty.")

        completed_steps = _normalize_workflow_steps(
            case.get("completed_workflow_steps"),
            f"{case_field}.completed_workflow_steps",
        )

        task_success = expected_result == actual_result

        tool_calls_evaluated = bool(expected_tool_calls or actual_tool_calls)

        tool_calls_correct = (
            expected_tool_calls == actual_tool_calls if tool_calls_evaluated else None
        )

        workflow_completed = expected_steps == completed_steps

        case_results.append(
            {
                "case_id": case_id,
                "task": task,
                "expected_result": expected_result,
                "actual_result": actual_result,
                "task_success": task_success,
                "expected_tool_calls": expected_tool_calls,
                "actual_tool_calls": actual_tool_calls,
                "tool_calls_evaluated": tool_calls_evaluated,
                "tool_calls_correct": tool_calls_correct,
                "expected_workflow_steps": expected_steps,
                "completed_workflow_steps": completed_steps,
                "workflow_completed": workflow_completed,
            }
        )

    tool_evaluations = [
        result["tool_calls_correct"] for result in case_results if result["tool_calls_evaluated"]
    ]

    summary = {
        "total_cases": len(case_results),
        "task_success_rate": fmean(float(result["task_success"]) for result in case_results),
        "task_success_count": sum(result["task_success"] for result in case_results),
        "tool_call_accuracy": (
            fmean(float(value) for value in tool_evaluations) if tool_evaluations else None
        ),
        "tool_call_evaluated_case_count": len(tool_evaluations),
        "workflow_completion_rate": fmean(
            float(result["workflow_completed"]) for result in case_results
        ),
        "workflow_completed_count": sum(result["workflow_completed"] for result in case_results),
    }

    limitations = [
        "Agent evaluation uses recorded synthetic test results when data_origin is synthetic.",
        "Task success uses exact JSON result comparison.",
        "Tool-call accuracy requires exact ordered tool-name and argument matching.",
        "Workflow completion requires exact ordered step matching.",
        "These deterministic metrics do not establish semantic or production agent reliability.",
    ]

    if dataset["data_origin"] != "synthetic":
        limitations = [item for item in limitations if "synthetic test results" not in item]

    report_path = Path(output_path).expanduser()

    if not report_path.is_absolute():
        report_path = Path.cwd() / report_path

    report = {
        "evaluation_type": "agent_execution_evaluation",
        "dataset_metadata": {
            "dataset_id": dataset["dataset_id"],
            "dataset_version": dataset["dataset_version"],
            "data_origin": dataset["data_origin"],
        },
        "metric_names": list(AGENT_METRIC_NAMES),
        "summary": summary,
        "case_results": case_results,
        "limitations": limitations,
        "report_path": str(report_path),
    }

    try:
        report_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        report_json = json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )

        report_path.write_text(
            report_json,
            encoding="utf-8",
        )

    except (OSError, TypeError, ValueError) as exc:
        raise AgentEvaluationError(
            f"Failed to save agent evaluation report: {report_path}"
        ) from exc

    return report
