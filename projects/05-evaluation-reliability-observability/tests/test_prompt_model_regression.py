from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ai_evaluation_reliability_observability.prompt_model_regression import (
    PromptModelRegressionError,
    compare_prompt_model_regression,
)


def _case(
    case_id: str = "RAG-001",
    *,
    faithfulness: float | None = 0.8,
    citation_correct: bool = True,
    citation_f1: float = 1.0,
) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "faithfulness": faithfulness,
        "citation_evaluation": {
            "citation_correct": citation_correct,
            "citation_f1": citation_f1,
        },
    }


def _report(
    *,
    dataset_id: str = "phase5-test-dataset",
    dataset_version: str = "1.0.0",
    generation_model: str = "granite3.3:2b",
    embedding_model: str = "nomic-embed-text:v1.5",
    retrieval_fixture_id: str = "retrieval-v1",
    answer_fixture_id: str = "answer-v1",
    summary: dict[str, Any] | None = None,
    cases: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "dataset_metadata": {
            "dataset_id": dataset_id,
            "dataset_version": dataset_version,
            "data_origin": "synthetic",
            "retrieval_fixture": {
                "fixture_id": retrieval_fixture_id,
                "fixture_version": "1.0",
            },
            "answer_fixture": {
                "fixture_id": answer_fixture_id,
                "fixture_version": "1.0",
                "answer_origin": "manually_authored",
            },
        },
        "models": {
            "generation": generation_model,
            "embedding": embedding_model,
        },
        "metric_names": [
            "faithfulness",
            "answer_relevancy",
        ],
        "custom_metric_names": [
            "citation_correctness_rate",
        ],
        "summary": (
            summary
            if summary is not None
            else {
                "faithfulness": 0.8,
                "answer_relevancy": 0.7,
                "citation_correctness_rate": 1.0,
            }
        ),
        "case_results": (cases if cases is not None else [_case()]),
    }


def _write_report(
    path: Path,
    report: dict[str, Any],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def _compare(
    tmp_path: Path,
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, Any]:
    baseline_path = _write_report(
        tmp_path / "baseline.json",
        baseline,
    )
    candidate_path = _write_report(
        tmp_path / "candidate.json",
        candidate,
    )

    return compare_prompt_model_regression(
        baseline_path,
        candidate_path,
        output_path=tmp_path / "reports" / "regression.json",
    )


def test_regression_comparison_persists_report(
    tmp_path: Path,
) -> None:
    baseline = _report()

    candidate = _report(
        generation_model="granite3.3:2b",
        embedding_model="nomic-embed-text:v1.5",
        retrieval_fixture_id="retrieval-v1",
        answer_fixture_id="answer-v2",
        summary={
            "faithfulness": 0.6,
            "answer_relevancy": 0.9,
            "citation_correctness_rate": 0.75,
        },
    )

    result = _compare(tmp_path, baseline, candidate)

    output_path = tmp_path / "reports" / "regression.json"

    assert output_path.is_file()
    assert result["comparison_status"] == "completed"
    assert result["regression_verdict"] == "not_assessed"
    assert result["report_path"] == str(output_path)

    saved_report = json.loads(output_path.read_text(encoding="utf-8"))

    assert saved_report["report_path"] == str(output_path)
    assert saved_report["evaluation_type"] == "prompt_model_regression_comparison"


def test_regression_comparison_calculates_metric_deltas(
    tmp_path: Path,
) -> None:
    baseline = _report(
        summary={
            "faithfulness": 0.8,
            "answer_relevancy": 0.6,
            "citation_correctness_rate": 1.0,
        }
    )

    candidate = _report(
        summary={
            "faithfulness": 0.6,
            "answer_relevancy": 0.9,
            "citation_correctness_rate": 0.75,
        }
    )

    result = _compare(tmp_path, baseline, candidate)

    metrics = result["summary_metric_comparisons"]

    assert metrics["faithfulness"]["status"] == "compared"
    assert metrics["faithfulness"]["delta"] == pytest.approx(-0.2)

    assert metrics["answer_relevancy"]["delta"] == pytest.approx(0.3)

    assert metrics["citation_correctness_rate"]["delta"] == pytest.approx(-0.25)


def test_regression_comparison_detects_identity_changes(
    tmp_path: Path,
) -> None:
    baseline = _report()

    candidate = _report(
        generation_model="granite3.3:2b-candidate",
        answer_fixture_id="answer-v2",
    )

    result = _compare(tmp_path, baseline, candidate)

    identities = result["identity_comparisons"]

    assert identities["generation_model"]["status"] == "changed"
    assert identities["embedding_model"]["status"] == "unchanged"
    assert identities["retrieval_fixture"]["status"] == "unchanged"
    assert identities["answer_fixture"]["status"] == "changed"


def test_regression_comparison_handles_null_metrics(
    tmp_path: Path,
) -> None:
    baseline = _report(
        summary={
            "faithfulness": 0.8,
            "answer_relevancy": 0.7,
        }
    )

    candidate = _report(
        summary={
            "faithfulness": None,
            "answer_relevancy": 0.9,
        }
    )

    result = _compare(tmp_path, baseline, candidate)

    faithfulness = result["summary_metric_comparisons"]["faithfulness"]

    assert faithfulness["status"] == "not_comparable"
    assert faithfulness["delta"] is None
    assert "faithfulness" in result["not_comparable_metrics"]

    assert result["summary_metric_comparisons"]["answer_relevancy"]["delta"] == pytest.approx(0.2)


def test_regression_comparison_handles_case_level_metrics(
    tmp_path: Path,
) -> None:
    baseline = _report(
        cases=[
            _case(
                faithfulness=0.8,
                citation_correct=True,
                citation_f1=1.0,
            )
        ]
    )

    candidate = _report(
        cases=[
            _case(
                faithfulness=0.5,
                citation_correct=False,
                citation_f1=0.5,
            )
        ]
    )

    result = _compare(tmp_path, baseline, candidate)

    case = result["case_comparisons"][0]
    comparisons = case["field_comparisons"]

    assert case["case_id"] == "RAG-001"

    assert comparisons["faithfulness"]["delta"] == pytest.approx(-0.3)

    assert comparisons["citation_evaluation.citation_f1"]["delta"] == pytest.approx(-0.5)

    assert comparisons["citation_evaluation.citation_correct"]["changed"] is True


def test_regression_comparison_rejects_dataset_id_mismatch(
    tmp_path: Path,
) -> None:
    baseline = _report()
    candidate = _report(dataset_id="different-dataset")

    baseline_path = _write_report(tmp_path / "baseline.json", baseline)
    candidate_path = _write_report(tmp_path / "candidate.json", candidate)

    with pytest.raises(
        PromptModelRegressionError,
        match="dataset_id",
    ):
        compare_prompt_model_regression(
            baseline_path,
            candidate_path,
        )


def test_regression_comparison_rejects_dataset_version_mismatch(
    tmp_path: Path,
) -> None:
    baseline = _report()
    candidate = _report(dataset_version="2.0.0")

    baseline_path = _write_report(tmp_path / "baseline.json", baseline)
    candidate_path = _write_report(tmp_path / "candidate.json", candidate)

    with pytest.raises(
        PromptModelRegressionError,
        match="dataset_version",
    ):
        compare_prompt_model_regression(
            baseline_path,
            candidate_path,
        )


def test_regression_comparison_rejects_case_coverage_mismatch(
    tmp_path: Path,
) -> None:
    baseline = _report(
        cases=[
            _case("RAG-001"),
            _case("RAG-002"),
        ]
    )

    candidate = _report(
        cases=[
            _case("RAG-001"),
            _case("RAG-003"),
        ]
    )

    baseline_path = _write_report(tmp_path / "baseline.json", baseline)
    candidate_path = _write_report(tmp_path / "candidate.json", candidate)

    with pytest.raises(
        PromptModelRegressionError,
        match="case coverage mismatch",
    ):
        compare_prompt_model_regression(
            baseline_path,
            candidate_path,
        )


def test_regression_comparison_rejects_duplicate_case_ids(
    tmp_path: Path,
) -> None:
    baseline = _report(
        cases=[
            _case("RAG-001"),
            _case("RAG-001"),
        ]
    )

    candidate = _report()

    baseline_path = _write_report(tmp_path / "baseline.json", baseline)
    candidate_path = _write_report(tmp_path / "candidate.json", candidate)

    with pytest.raises(
        PromptModelRegressionError,
        match="duplicate case ID",
    ):
        compare_prompt_model_regression(
            baseline_path,
            candidate_path,
        )


def test_regression_comparison_rejects_empty_case_results(
    tmp_path: Path,
) -> None:
    baseline = _report(cases=[])
    candidate = _report()

    baseline_path = _write_report(tmp_path / "baseline.json", baseline)
    candidate_path = _write_report(tmp_path / "candidate.json", candidate)

    with pytest.raises(
        PromptModelRegressionError,
        match="non-empty case_results",
    ):
        compare_prompt_model_regression(
            baseline_path,
            candidate_path,
        )


def test_regression_comparison_rejects_invalid_json(
    tmp_path: Path,
) -> None:
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(
        '{"invalid": ',
        encoding="utf-8",
    )

    candidate_path = _write_report(
        tmp_path / "candidate.json",
        _report(),
    )

    with pytest.raises(
        PromptModelRegressionError,
        match="Invalid JSON",
    ):
        compare_prompt_model_regression(
            baseline_path,
            candidate_path,
        )


def test_regression_comparison_rejects_non_object_report(
    tmp_path: Path,
) -> None:
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(
        "[]",
        encoding="utf-8",
    )

    candidate_path = _write_report(
        tmp_path / "candidate.json",
        _report(),
    )

    with pytest.raises(
        PromptModelRegressionError,
        match="JSON object",
    ):
        compare_prompt_model_regression(
            baseline_path,
            candidate_path,
        )


def test_regression_comparison_rejects_duplicate_metric_names(
    tmp_path: Path,
) -> None:
    baseline = _report()
    baseline["metric_names"] = [
        "faithfulness",
        "faithfulness",
    ]

    candidate = _report()

    baseline_path = _write_report(tmp_path / "baseline.json", baseline)
    candidate_path = _write_report(tmp_path / "candidate.json", candidate)

    with pytest.raises(
        PromptModelRegressionError,
        match="duplicates",
    ):
        compare_prompt_model_regression(
            baseline_path,
            candidate_path,
        )
