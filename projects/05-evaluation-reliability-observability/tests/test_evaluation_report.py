import json
from pathlib import Path

import pytest

from ai_evaluation_reliability_observability.evaluation_report import (
    EvaluationReportError,
    write_evaluation_report,
)


def _valid_report() -> dict:
    return {
        "dataset_id": "phase5-rag-baseline-v1",
        "dataset_version": "1.0.0",
        "k": 3,
        "metric_scope": "Synthetic document-level evaluation.",
        "summary": {
            "total_cases": 4,
            "evaluated_case_count": 3,
            "excluded_case_count": 1,
        },
        "aggregate_metrics": {
            "precision_at_k": {
                "mean": 0.4444,
                "evaluated_case_count": 3,
            }
        },
        "case_results": [
            {
                "case_id": "RAG-001",
                "retrieved_document_ids": ["DOC-001"],
            }
        ],
    }


def test_writes_report_and_creates_parent_directories(
    tmp_path: Path,
) -> None:
    report = _valid_report()
    report["description"] = "পরীক্ষামূলক evaluation report"

    output_path = tmp_path / "nested" / "reports" / "evaluation.json"

    result = write_evaluation_report(report, output_path)

    assert result == output_path
    assert output_path.is_file()

    serialized = output_path.read_text(encoding="utf-8")
    loaded_report = json.loads(serialized)

    assert loaded_report == report
    assert "পরীক্ষামূলক evaluation report" in serialized
    assert serialized.endswith("\n")


def test_writes_deterministic_json(
    tmp_path: Path,
) -> None:
    report = _valid_report()

    reordered_report = dict(reversed(list(report.items())))

    first_path = tmp_path / "first.json"
    second_path = tmp_path / "second.json"

    write_evaluation_report(report, first_path)
    write_evaluation_report(reordered_report, second_path)

    assert first_path.read_bytes() == second_path.read_bytes()


def test_rejects_non_mapping_report(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        EvaluationReportError,
        match="must be a mapping",
    ):
        write_evaluation_report(
            [],
            tmp_path / "report.json",
        )


def test_rejects_missing_required_fields(
    tmp_path: Path,
) -> None:
    report = _valid_report()
    del report["k"]

    with pytest.raises(
        EvaluationReportError,
        match="missing required fields",
    ):
        write_evaluation_report(
            report,
            tmp_path / "report.json",
        )


def test_rejects_non_json_values_and_preserves_cause(
    tmp_path: Path,
) -> None:
    report = _valid_report()
    report["case_results"] = [object()]

    with pytest.raises(
        EvaluationReportError,
        match="non-JSON-compatible values",
    ) as exc_info:
        write_evaluation_report(
            report,
            tmp_path / "report.json",
        )

    assert isinstance(exc_info.value.__cause__, TypeError)


def test_rejects_nan_values_and_preserves_cause(
    tmp_path: Path,
) -> None:
    report = _valid_report()
    report["summary"]["invalid_metric"] = float("nan")

    with pytest.raises(
        EvaluationReportError,
        match="non-JSON-compatible values",
    ) as exc_info:
        write_evaluation_report(
            report,
            tmp_path / "report.json",
        )

    assert isinstance(exc_info.value.__cause__, ValueError)


def test_rejects_existing_directory_as_destination(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "existing-directory"
    directory.mkdir()

    with pytest.raises(
        EvaluationReportError,
        match="destination is not a file",
    ):
        write_evaluation_report(
            _valid_report(),
            directory,
        )
