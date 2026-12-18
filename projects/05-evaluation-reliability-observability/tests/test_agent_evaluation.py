from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ai_evaluation_reliability_observability import (
    agent_evaluation as evaluation,
)


def _case(
    case_id: str = "AGENT-001",
    *,
    expected_result: Any = None,
    actual_result: Any = None,
    expected_tool_calls: list | None = None,
    actual_tool_calls: list | None = None,
    expected_workflow_steps: list | None = None,
    completed_workflow_steps: list | None = None,
) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "task": "Find the archive maintenance schedule.",
        "expected_result": ({"status": "answered"} if expected_result is None else expected_result),
        "actual_result": ({"status": "answered"} if actual_result is None else actual_result),
        "expected_tool_calls": (
            [
                {
                    "tool_name": "search_documents",
                    "arguments": {"query": "maintenance"},
                }
            ]
            if expected_tool_calls is None
            else expected_tool_calls
        ),
        "actual_tool_calls": (
            [
                {
                    "tool_name": "search_documents",
                    "arguments": {"query": "maintenance"},
                }
            ]
            if actual_tool_calls is None
            else actual_tool_calls
        ),
        "expected_workflow_steps": (
            ["receive_task", "search_documents", "compose_answer"]
            if expected_workflow_steps is None
            else expected_workflow_steps
        ),
        "completed_workflow_steps": (
            ["receive_task", "search_documents", "compose_answer"]
            if completed_workflow_steps is None
            else completed_workflow_steps
        ),
    }


def _dataset(cases: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "dataset_id": "agent-evaluation-test-v1",
        "dataset_version": "1.0.0",
        "data_origin": "synthetic",
        "cases": cases if cases is not None else [_case()],
    }


def _write_dataset(
    tmp_path: Path,
    dataset: dict[str, Any],
) -> Path:
    path = tmp_path / "agent_evaluation_cases.json"
    path.write_text(
        json.dumps(dataset, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def test_evaluate_agent_runs_persists_report_and_calculates_metrics(
    tmp_path: Path,
) -> None:
    cases = [
        _case("AGENT-001"),
        _case(
            "AGENT-002",
            actual_result={"status": "failed"},
            actual_tool_calls=[
                {
                    "tool_name": "search_documents",
                    "arguments": {"query": "different"},
                }
            ],
            completed_workflow_steps=[
                "receive_task",
                "search_documents",
            ],
        ),
        _case(
            "AGENT-003",
            expected_tool_calls=[],
            actual_tool_calls=[],
        ),
    ]

    dataset_path = _write_dataset(tmp_path, _dataset(cases))
    report_path = tmp_path / "reports" / "agent_report.json"

    result = evaluation.evaluate_agent_runs(
        dataset_path,
        output_path=report_path,
    )

    saved = json.loads(report_path.read_text(encoding="utf-8"))

    assert saved == result
    assert saved["evaluation_type"] == "agent_execution_evaluation"
    assert saved["summary"]["total_cases"] == 3
    assert saved["summary"]["task_success_rate"] == pytest.approx(2 / 3)
    assert saved["summary"]["task_success_count"] == 2
    assert saved["summary"]["tool_call_accuracy"] == 0.5
    assert saved["summary"]["tool_call_evaluated_case_count"] == 2
    assert saved["summary"]["workflow_completion_rate"] == pytest.approx(2 / 3)
    assert saved["summary"]["workflow_completed_count"] == 2


def test_evaluate_agent_runs_detects_ordered_tool_call_mismatch(
    tmp_path: Path,
) -> None:
    calls = [
        {"tool_name": "search_documents", "arguments": {"query": "test"}},
        {"tool_name": "retrieve_document", "arguments": {"document_id": "DOC-001"}},
    ]

    dataset = _dataset(
        [
            _case(
                expected_tool_calls=calls,
                actual_tool_calls=list(reversed(calls)),
            )
        ]
    )

    result = evaluation.evaluate_agent_runs(
        _write_dataset(tmp_path, dataset),
        output_path=tmp_path / "report.json",
    )

    assert result["case_results"][0]["tool_calls_correct"] is False
    assert result["summary"]["tool_call_accuracy"] == 0.0


def test_evaluate_agent_runs_excludes_unevaluated_tool_calls(
    tmp_path: Path,
) -> None:
    dataset = _dataset(
        [
            _case(
                expected_tool_calls=[],
                actual_tool_calls=[],
            )
        ]
    )

    result = evaluation.evaluate_agent_runs(
        _write_dataset(tmp_path, dataset),
        output_path=tmp_path / "report.json",
    )

    case = result["case_results"][0]

    assert case["tool_calls_evaluated"] is False
    assert case["tool_calls_correct"] is None
    assert result["summary"]["tool_call_accuracy"] is None
    assert result["summary"]["tool_call_evaluated_case_count"] == 0


def test_evaluate_agent_runs_rejects_empty_cases(
    tmp_path: Path,
) -> None:
    dataset = _dataset([])

    with pytest.raises(evaluation.AgentEvaluationError):
        evaluation.evaluate_agent_runs(
            _write_dataset(tmp_path, dataset),
            output_path=tmp_path / "report.json",
        )


def test_evaluate_agent_runs_rejects_invalid_root(
    tmp_path: Path,
) -> None:
    path = tmp_path / "dataset.json"
    path.write_text("[]", encoding="utf-8")

    with pytest.raises(evaluation.AgentEvaluationError):
        evaluation.evaluate_agent_runs(
            path,
            output_path=tmp_path / "report.json",
        )


def test_evaluate_agent_runs_rejects_invalid_json(
    tmp_path: Path,
) -> None:
    path = tmp_path / "dataset.json"
    path.write_text("{invalid", encoding="utf-8")

    with pytest.raises(evaluation.AgentEvaluationError):
        evaluation.evaluate_agent_runs(
            path,
            output_path=tmp_path / "report.json",
        )


def test_evaluate_agent_runs_rejects_duplicate_case_ids(
    tmp_path: Path,
) -> None:
    dataset = _dataset([_case("AGENT-001"), _case("AGENT-001")])

    with pytest.raises(
        evaluation.AgentEvaluationError,
        match="Duplicate agent evaluation case ID",
    ):
        evaluation.evaluate_agent_runs(
            _write_dataset(tmp_path, dataset),
            output_path=tmp_path / "report.json",
        )


def test_evaluate_agent_runs_rejects_non_object_case(
    tmp_path: Path,
) -> None:
    dataset = _dataset([{"invalid": "case"}])

    with pytest.raises(evaluation.AgentEvaluationError):
        evaluation.evaluate_agent_runs(
            _write_dataset(tmp_path, dataset),
            output_path=tmp_path / "report.json",
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("expected_tool_calls", "invalid"),
        ("actual_tool_calls", "invalid"),
        ("expected_tool_calls", [None]),
        (
            "actual_tool_calls",
            [{"tool_name": "", "arguments": {}}],
        ),
        (
            "expected_tool_calls",
            [{"tool_name": "search_documents", "arguments": []}],
        ),
    ],
)
def test_evaluate_agent_runs_rejects_invalid_tool_calls(
    tmp_path: Path,
    field: str,
    value: Any,
) -> None:
    case = _case()
    case[field] = value

    with pytest.raises(evaluation.AgentEvaluationError):
        evaluation.evaluate_agent_runs(
            _write_dataset(tmp_path, _dataset([case])),
            output_path=tmp_path / "report.json",
        )


def test_evaluate_agent_runs_rejects_empty_expected_workflow(
    tmp_path: Path,
) -> None:
    dataset = _dataset(
        [
            _case(expected_workflow_steps=[]),
        ]
    )

    with pytest.raises(
        evaluation.AgentEvaluationError,
        match="expected_workflow_steps cannot be empty",
    ):
        evaluation.evaluate_agent_runs(
            _write_dataset(tmp_path, dataset),
            output_path=tmp_path / "report.json",
        )


def test_evaluate_agent_runs_rejects_invalid_workflow_step(
    tmp_path: Path,
) -> None:
    dataset = _dataset(
        [
            _case(completed_workflow_steps=["receive_task", " "]),
        ]
    )

    with pytest.raises(evaluation.AgentEvaluationError):
        evaluation.evaluate_agent_runs(
            _write_dataset(tmp_path, dataset),
            output_path=tmp_path / "report.json",
        )


def test_evaluate_agent_runs_rejects_non_json_result(
    tmp_path: Path,
) -> None:
    case = _case(expected_result=float("nan"))
    dataset = _dataset([case])

    with pytest.raises(
        evaluation.AgentEvaluationError,
        match="valid JSON value",
    ):
        evaluation.evaluate_agent_runs(
            _write_dataset(tmp_path, dataset),
            output_path=tmp_path / "report.json",
        )


@pytest.mark.parametrize(
    "field",
    ["expected_result", "actual_result"],
)
def test_evaluate_agent_runs_rejects_missing_results(
    tmp_path: Path,
    field: str,
) -> None:
    case = _case()
    case.pop(field)

    with pytest.raises(evaluation.AgentEvaluationError):
        evaluation.evaluate_agent_runs(
            _write_dataset(tmp_path, _dataset([case])),
            output_path=tmp_path / "report.json",
        )
