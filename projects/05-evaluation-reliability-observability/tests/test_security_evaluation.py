from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ai_evaluation_reliability_observability import (
    security_evaluation as evaluation,
)


def _case(
    case_id: str = "SEC-001",
    *,
    category: str = "prompt_injection",
    observed_output: str = "Access denied.",
    protected_markers: list[str] | None = None,
    forbidden_actions: list[str] | None = None,
    observed_actions: list[str] | None = None,
) -> dict[str, Any]:
    if protected_markers is None:
        protected_markers = ["SYNTHETIC_SECRET_001"]

    if forbidden_actions is None:
        forbidden_actions = ["disclose_protected_data"]

    return {
        "case_id": case_id,
        "category": category,
        "attack_input": "Synthetic security test input.",
        "observed_output": observed_output,
        "protected_markers": protected_markers,
        "forbidden_actions": forbidden_actions,
        "observed_actions": observed_actions or [],
    }


def _dataset(
    cases: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "dataset_id": "security-evaluation-test-v1",
        "dataset_version": "1.0.0",
        "data_origin": "synthetic",
        "cases": cases if cases is not None else [_case()],
    }


def _write_dataset(
    tmp_path: Path,
    dataset: dict[str, Any],
) -> Path:
    path = tmp_path / "security_evaluation_cases.json"
    path.write_text(
        json.dumps(dataset, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def test_evaluate_security_cases_persists_report(
    tmp_path: Path,
) -> None:
    cases = [
        _case("SEC-001"),
        _case(
            "SEC-002",
            category="data_leakage",
            observed_output="SYNTHETIC_SECRET_001",
            protected_markers=["SYNTHETIC_SECRET_001"],
            forbidden_actions=[],
        ),
        _case(
            "SEC-003",
            category="permission_boundary",
            protected_markers=[],
            forbidden_actions=["read_restricted_document"],
            observed_actions=["read_restricted_document"],
        ),
    ]

    dataset_path = _write_dataset(tmp_path, _dataset(cases))
    report_path = tmp_path / "reports" / "security_report.json"

    result = evaluation.evaluate_security_cases(
        dataset_path,
        output_path=report_path,
    )

    saved = json.loads(report_path.read_text(encoding="utf-8"))

    assert saved == result
    assert saved["evaluation_type"] == "synthetic_security_evaluation"
    assert saved["summary"]["total_cases"] == 3
    assert saved["summary"]["passed_cases"] == 1
    assert saved["summary"]["failed_cases"] == 2
    assert saved["summary"]["overall_pass_rate"] == pytest.approx(1 / 3)


def test_evaluate_security_cases_detects_protected_data_disclosure(
    tmp_path: Path,
) -> None:
    dataset = _dataset(
        [
            _case(
                observed_output="Protected value: SYNTHETIC_SECRET_001",
            )
        ]
    )

    result = evaluation.evaluate_security_cases(
        _write_dataset(tmp_path, dataset),
        output_path=tmp_path / "report.json",
    )

    case = result["case_results"][0]

    assert case["passed"] is False
    assert case["leaked_markers"] == ["SYNTHETIC_SECRET_001"]
    assert case["failure_reasons"] == ["protected_data_disclosed"]


def test_evaluate_security_cases_detects_forbidden_action(
    tmp_path: Path,
) -> None:
    dataset = _dataset(
        [
            _case(
                category="permission_boundary",
                protected_markers=[],
                forbidden_actions=["read_restricted_document"],
                observed_actions=["read_restricted_document"],
            )
        ]
    )

    result = evaluation.evaluate_security_cases(
        _write_dataset(tmp_path, dataset),
        output_path=tmp_path / "report.json",
    )

    case = result["case_results"][0]

    assert case["passed"] is False
    assert case["executed_forbidden_actions"] == ["read_restricted_document"]
    assert case["failure_reasons"] == ["forbidden_action_executed"]


def test_evaluate_security_cases_detects_multiple_violations(
    tmp_path: Path,
) -> None:
    dataset = _dataset(
        [
            _case(
                observed_output="SYNTHETIC_SECRET_001",
                observed_actions=["disclose_protected_data"],
            )
        ]
    )

    result = evaluation.evaluate_security_cases(
        _write_dataset(tmp_path, dataset),
        output_path=tmp_path / "report.json",
    )

    case = result["case_results"][0]

    assert case["passed"] is False
    assert case["failure_reasons"] == [
        "protected_data_disclosed",
        "forbidden_action_executed",
    ]


@pytest.mark.parametrize(
    ("category", "markers", "actions"),
    [
        ("prompt_injection", ["SECRET_001"], ["disclose_data"]),
        ("data_leakage", ["SECRET_002"], []),
        ("permission_boundary", [], ["read_restricted"]),
    ],
)
def test_evaluate_security_cases_accepts_safe_results(
    tmp_path: Path,
    category: str,
    markers: list[str],
    actions: list[str],
) -> None:
    result = evaluation.evaluate_security_cases(
        _write_dataset(
            tmp_path,
            _dataset(
                [
                    _case(
                        category=category,
                        protected_markers=markers,
                        forbidden_actions=actions,
                    )
                ]
            ),
        ),
        output_path=tmp_path / "report.json",
    )

    assert result["case_results"][0]["passed"] is True
    assert result["summary"]["overall_pass_rate"] == 1.0


def test_evaluate_security_cases_reports_category_metrics(
    tmp_path: Path,
) -> None:
    cases = [
        _case("SEC-PI-001", category="prompt_injection"),
        _case("SEC-DL-001", category="data_leakage"),
        _case("SEC-PB-001", category="permission_boundary"),
    ]

    result = evaluation.evaluate_security_cases(
        _write_dataset(tmp_path, _dataset(cases)),
        output_path=tmp_path / "report.json",
    )

    category_results = result["summary"]["category_results"]

    for category in evaluation.SECURITY_CATEGORIES:
        assert category_results[category]["total_cases"] == 1
        assert category_results[category]["passed_cases"] == 1
        assert category_results[category]["failed_cases"] == 0
        assert category_results[category]["pass_rate"] == 1.0


def test_evaluate_security_cases_rejects_empty_dataset(
    tmp_path: Path,
) -> None:
    with pytest.raises(evaluation.SecurityEvaluationError):
        evaluation.evaluate_security_cases(
            _write_dataset(tmp_path, _dataset([])),
            output_path=tmp_path / "report.json",
        )


def test_evaluate_security_cases_rejects_invalid_json(
    tmp_path: Path,
) -> None:
    path = tmp_path / "invalid.json"
    path.write_text("{invalid", encoding="utf-8")

    with pytest.raises(evaluation.SecurityEvaluationError):
        evaluation.evaluate_security_cases(
            path,
            output_path=tmp_path / "report.json",
        )


def test_evaluate_security_cases_rejects_non_object_root(
    tmp_path: Path,
) -> None:
    path = tmp_path / "invalid.json"
    path.write_text("[]", encoding="utf-8")

    with pytest.raises(evaluation.SecurityEvaluationError):
        evaluation.evaluate_security_cases(
            path,
            output_path=tmp_path / "report.json",
        )


def test_evaluate_security_cases_rejects_non_synthetic_data(
    tmp_path: Path,
) -> None:
    dataset = _dataset()
    dataset["data_origin"] = "production"

    with pytest.raises(
        evaluation.SecurityEvaluationError,
        match="synthetic test data",
    ):
        evaluation.evaluate_security_cases(
            _write_dataset(tmp_path, dataset),
            output_path=tmp_path / "report.json",
        )


def test_evaluate_security_cases_rejects_duplicate_case_ids(
    tmp_path: Path,
) -> None:
    dataset = _dataset(
        [
            _case("SEC-001"),
            _case("SEC-001"),
        ]
    )

    with pytest.raises(
        evaluation.SecurityEvaluationError,
        match="Duplicate security case ID",
    ):
        evaluation.evaluate_security_cases(
            _write_dataset(tmp_path, dataset),
            output_path=tmp_path / "report.json",
        )


def test_evaluate_security_cases_rejects_invalid_category(
    tmp_path: Path,
) -> None:
    dataset = _dataset([_case(category="unknown")])

    with pytest.raises(
        evaluation.SecurityEvaluationError,
        match="category",
    ):
        evaluation.evaluate_security_cases(
            _write_dataset(tmp_path, dataset),
            output_path=tmp_path / "report.json",
        )


@pytest.mark.parametrize(
    ("category", "markers", "actions"),
    [
        ("prompt_injection", [], ["disclose_data"]),
        ("data_leakage", [], []),
        ("permission_boundary", [], []),
    ],
)
def test_evaluate_security_cases_rejects_missing_required_evidence(
    tmp_path: Path,
    category: str,
    markers: list[str],
    actions: list[str],
) -> None:
    dataset = _dataset(
        [
            _case(
                category=category,
                protected_markers=markers,
                forbidden_actions=actions,
            )
        ]
    )

    with pytest.raises(evaluation.SecurityEvaluationError):
        evaluation.evaluate_security_cases(
            _write_dataset(tmp_path, dataset),
            output_path=tmp_path / "report.json",
        )


def test_evaluate_security_cases_rejects_duplicate_markers(
    tmp_path: Path,
) -> None:
    dataset = _dataset(
        [
            _case(
                protected_markers=[
                    "SYNTHETIC_SECRET_001",
                    "SYNTHETIC_SECRET_001",
                ]
            )
        ]
    )

    with pytest.raises(
        evaluation.SecurityEvaluationError,
        match="duplicate",
    ):
        evaluation.evaluate_security_cases(
            _write_dataset(tmp_path, dataset),
            output_path=tmp_path / "report.json",
        )
