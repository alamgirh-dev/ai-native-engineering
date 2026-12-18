import json
from pathlib import Path
from typing import Any

import pytest

from ai_evaluation_reliability_observability.evaluation_pipeline import (
    EvaluationPipelineError,
    run_baseline_evaluation,
)
from ai_evaluation_reliability_observability.evaluation_runner import (
    EvaluationRunError,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = PROJECT_ROOT / "data" / "evaluation" / "rag_test_cases.json"

FIXTURE_PATH = PROJECT_ROOT / "data" / "evaluation" / "retrieval_results_baseline.json"


def _load_fixture() -> dict[str, Any]:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _write_fixture(
    tmp_path: Path,
    fixture: dict[str, Any],
) -> Path:
    fixture_path = tmp_path / "fixture.json"

    fixture_path.write_text(
        json.dumps(fixture),
        encoding="utf-8",
    )

    return fixture_path


def _run_pipeline(
    tmp_path: Path,
    fixture: dict[str, Any],
) -> dict[str, Any]:
    return run_baseline_evaluation(
        dataset_path=DATASET_PATH,
        fixture_path=_write_fixture(tmp_path, fixture),
        report_path=tmp_path / "reports" / "evaluation-report.json",
    )


def test_runs_end_to_end_and_persists_report(
    tmp_path: Path,
) -> None:
    result = _run_pipeline(
        tmp_path,
        _load_fixture(),
    )

    report_path = Path(result["report_path"])

    assert report_path.is_file()

    saved_report = json.loads(report_path.read_text(encoding="utf-8"))

    assert saved_report == result["report"]

    assert saved_report["evaluation_type"] == "synthetic_baseline"
    assert saved_report["data_origin"] == "synthetic"

    assert saved_report["summary"] == {
        "total_cases": 4,
        "evaluated_case_count": 3,
        "excluded_case_count": 1,
    }

    assert saved_report["aggregate_metrics"]["precision_at_k"]["mean"] == (pytest.approx(4 / 9))

    assert saved_report["aggregate_metrics"]["recall_at_k"]["mean"] == (pytest.approx(1.0))


def test_rejects_invalid_fixture_json(
    tmp_path: Path,
) -> None:
    fixture_path = tmp_path / "invalid.json"

    fixture_path.write_text(
        "{ invalid json",
        encoding="utf-8",
    )

    with pytest.raises(
        EvaluationPipelineError,
        match="Invalid JSON",
    ):
        run_baseline_evaluation(
            DATASET_PATH,
            fixture_path,
            tmp_path / "report.json",
        )


def test_rejects_non_object_fixture(
    tmp_path: Path,
) -> None:
    fixture_path = tmp_path / "fixture.json"

    fixture_path.write_text(
        "[]",
        encoding="utf-8",
    )

    with pytest.raises(
        EvaluationPipelineError,
        match="JSON object",
    ):
        run_baseline_evaluation(
            DATASET_PATH,
            fixture_path,
            tmp_path / "report.json",
        )


def test_rejects_missing_fixture_fields(
    tmp_path: Path,
) -> None:
    fixture = _load_fixture()
    del fixture["fixture_version"]

    with pytest.raises(
        EvaluationPipelineError,
        match="missing required fields",
    ):
        _run_pipeline(tmp_path, fixture)


def test_rejects_dataset_id_mismatch(
    tmp_path: Path,
) -> None:
    fixture = _load_fixture()
    fixture["dataset_id"] = "unknown-dataset"

    with pytest.raises(
        EvaluationPipelineError,
        match="dataset_id does not match",
    ):
        _run_pipeline(tmp_path, fixture)


def test_rejects_dataset_version_mismatch(
    tmp_path: Path,
) -> None:
    fixture = _load_fixture()
    fixture["dataset_version"] = "99.0.0"

    with pytest.raises(
        EvaluationPipelineError,
        match="dataset_version does not match",
    ):
        _run_pipeline(tmp_path, fixture)


def test_rejects_non_synthetic_fixture(
    tmp_path: Path,
) -> None:
    fixture = _load_fixture()
    fixture["data_origin"] = "external"

    with pytest.raises(
        EvaluationPipelineError,
        match="synthetic fixtures only",
    ):
        _run_pipeline(tmp_path, fixture)


@pytest.mark.parametrize(
    "invalid_k",
    [0, -1, True, 1.5],
)
def test_rejects_invalid_retrieval_configuration(
    tmp_path: Path,
    invalid_k: object,
) -> None:
    fixture = _load_fixture()
    fixture["retrieval_configuration"]["k"] = invalid_k

    with pytest.raises(
        EvaluationPipelineError,
        match="positive integer k",
    ):
        _run_pipeline(tmp_path, fixture)


def test_rejects_missing_retrieval_case(
    tmp_path: Path,
) -> None:
    fixture = _load_fixture()
    del fixture["retrieval_results_by_case"]["RAG-003"]

    with pytest.raises(
        EvaluationRunError,
        match="Missing retrieval results",
    ):
        _run_pipeline(tmp_path, fixture)


def test_rejects_invalid_retrieval_results_type(
    tmp_path: Path,
) -> None:
    fixture = _load_fixture()
    fixture["retrieval_results_by_case"] = []

    with pytest.raises(
        EvaluationPipelineError,
        match="must be a JSON object",
    ):
        _run_pipeline(tmp_path, fixture)
