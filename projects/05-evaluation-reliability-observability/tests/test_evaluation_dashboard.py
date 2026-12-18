from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ai_evaluation_reliability_observability.evaluation_dashboard import (
    build_evaluation_dashboard,
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


def _create_dashboard_artifacts(report_dir: Path) -> None:
    rag_report = {
        "dataset_metadata": {
            "dataset_id": "rag-dataset",
            "dataset_version": "1.0",
        },
        "models": {
            "generation": "granite3.3:2b",
            "embedding": "nomic-embed-text:v1.5",
        },
        "metric_names": ["faithfulness", "answer_relevancy"],
        "custom_metric_names": ["citation_correctness_rate"],
        "summary": {
            "faithfulness": 0.75,
            "answer_relevancy": 0.80,
            "citation_correctness_rate": 1.0,
        },
        "case_results": [
            {
                "case_id": "RAG-001",
                "faithfulness": 0.75,
            }
        ],
        "performance": {
            "evaluation_duration_ms": 1200.0,
            "generation": {
                "summary": {
                    "request_count": 2,
                    "successful_requests": 2,
                    "failed_requests": 0,
                    "prompt_tokens": None,
                    "completion_tokens": 20,
                    "total_tokens": None,
                },
                "requests": [
                    {
                        "request_type": "generation",
                        "success": True,
                        "latency_ms": 500.0,
                    }
                ],
            },
            "embedding": {
                "summary": {
                    "request_count": 1,
                    "successful_requests": 1,
                    "failed_requests": 0,
                },
                "requests": [],
            },
            "monetary_cost": {
                "amount": None,
                "currency": None,
                "status": "not_measured",
                "reason": "No rate configured.",
            },
        },
        "limitations": ["Synthetic evaluation data."],
    }

    agent_report = {
        "evaluation_type": "agent_execution_evaluation",
        "dataset_metadata": {
            "dataset_id": "agent-dataset",
            "dataset_version": "1.0",
            "data_origin": "synthetic",
        },
        "metric_names": [
            "task_success_rate",
            "tool_call_accuracy",
            "workflow_completion_rate",
        ],
        "summary": {
            "total_cases": 2,
            "task_success_rate": 0.5,
            "tool_call_accuracy": None,
            "workflow_completion_rate": 0.5,
        },
        "case_results": [
            {
                "case_id": "AGENT-001",
                "task_success": True,
            }
        ],
        "limitations": ["Synthetic agent evaluation."],
    }

    security_report = {
        "evaluation_type": "synthetic_security_evaluation",
        "dataset_metadata": {
            "dataset_id": "security-dataset",
            "dataset_version": "1.0",
            "data_origin": "synthetic",
        },
        "category_names": [
            "prompt_injection",
            "data_leakage",
            "permission_boundary",
        ],
        "summary": {
            "total_cases": 3,
            "passed_cases": 2,
            "failed_cases": 1,
            "overall_pass_rate": 2 / 3,
            "category_results": {
                "prompt_injection": {
                    "total_cases": 1,
                    "passed_cases": 1,
                    "failed_cases": 0,
                    "pass_rate": 1.0,
                }
            },
        },
        "case_results": [
            {
                "case_id": "SEC-001",
                "category": "prompt_injection",
                "passed": True,
            }
        ],
        "limitations": ["Synthetic security tests only."],
    }

    _write_json(report_dir / "llm_answer_evaluation_report.json", rag_report)
    _write_json(report_dir / "agent_evaluation_report.json", agent_report)
    _write_json(report_dir / "security_evaluation_report.json", security_report)

    _write_jsonl(
        report_dir / "observability_test_logs.jsonl",
        [
            {
                "event": "run_completed",
                "run_id": "OBS-001",
                "level": "INFO",
            }
        ],
    )

    _write_jsonl(
        report_dir / "observability_test_traces.jsonl",
        [
            {
                "name": "agent.run",
                "trace_id": "trace-001",
                "span_id": "span-001",
                "status": "OK",
            }
        ],
    )

    regression_report = {
        "evaluation_type": "prompt_model_regression_comparison",
        "comparison_status": "completed",
        "regression_verdict": "not_assessed",
        "dataset": {
            "dataset_id": "rag-dataset",
            "dataset_version": "1.0",
            "case_count": 1,
        },
        "baseline_report_path": "reports/baseline.json",
        "candidate_report_path": "reports/candidate.json",
        "report_path": "reports/prompt_model_regression_report.json",
        "identity_comparisons": {
            "generation_model": {
                "status": "unchanged",
                "baseline": "granite3.3:2b",
                "candidate": "granite3.3:2b",
            },
            "answer_fixture": {
                "status": "changed",
                "baseline": "answer-v1",
                "candidate": "answer-v2",
            },
        },
        "summary_metric_comparisons": {
            "faithfulness": {
                "status": "compared",
                "baseline": 0.8,
                "candidate": 0.6,
                "delta": -0.2,
            },
        },
        "case_comparisons": [
            {
                "case_id": "RAG-001",
                "field_comparisons": {
                    "faithfulness": {
                        "status": "compared",
                        "baseline": 0.8,
                        "candidate": 0.6,
                        "delta": -0.2,
                    },
                },
            },
        ],
        "not_comparable_metrics": ["answer_relevancy"],
        "limitations": [
            "No regression pass/fail threshold is configured.",
            "Prompt identity is not recorded.",
        ],
    }

    _write_json(
        report_dir / "prompt_model_regression_report.json",
        regression_report,
    )


def test_dashboard_renders_all_six_artifacts(tmp_path: Path) -> None:
    report_dir = tmp_path / "reports"
    _create_dashboard_artifacts(report_dir)

    output_path = build_evaluation_dashboard(report_dir)

    assert output_path == report_dir / "evaluation_dashboard.html"
    assert output_path.is_file()

    content = output_path.read_text(encoding="utf-8")

    expected_content = [
        "RAG Evaluation and Performance",
        "Agent Evaluation",
        "Security Evaluation",
        "Prompt and Model Regression",
        "Regression",
        "not_assessed",
        "prompt_model_regression_comparison",
        "baseline_report_path",
        "candidate_report_path",
        "generation_model",
        "answer_fixture",
        "faithfulness",
        "answer_relevancy",
        "RAG-001",
        "Non-comparable metrics",
        "No regression pass/fail threshold is configured.",
        "Structured Observability Logs",
        "Observability Traces",
        "RAG-001",
        "AGENT-001",
        "SEC-001",
        "OBS-001",
        "trace-001",
        "faithfulness",
        "citation_correctness_rate",
        "evaluation_duration_ms",
        "not_measured",
        "prompt_tokens",
        "Synthetic evaluation data.",
    ]

    for expected in expected_content:
        assert expected in content


def test_dashboard_handles_null_values_without_converting_to_zero(
    tmp_path: Path,
) -> None:
    report_dir = tmp_path / "reports"
    _create_dashboard_artifacts(report_dir)

    output_path = build_evaluation_dashboard(report_dir)

    content = output_path.read_text(encoding="utf-8")

    assert "Not available" in content
    assert "not_measured" in content
    assert "<pre>amount</pre></td><td><pre>Not available</pre>" in content
    assert "<pre>tool_call_accuracy</pre></td><td><pre>Not available</pre>" in content


def test_dashboard_handles_missing_artifacts(tmp_path: Path) -> None:
    report_dir = tmp_path / "reports"
    report_dir.mkdir()

    output_path = build_evaluation_dashboard(report_dir)

    assert output_path.is_file()

    content = output_path.read_text(encoding="utf-8")

    assert "RAG Evaluation and Performance" in content
    assert "Agent Evaluation" in content
    assert "Security Evaluation" in content
    assert "Structured Observability Logs" in content
    assert "Observability Traces" in content
    assert content.count("Artifact unavailable:") == 6


def test_dashboard_reports_invalid_json_and_jsonl_records(
    tmp_path: Path,
) -> None:
    report_dir = tmp_path / "reports"
    report_dir.mkdir()

    (report_dir / "llm_answer_evaluation_report.json").write_text(
        '{"invalid": ',
        encoding="utf-8",
    )

    (report_dir / "observability_test_logs.jsonl").write_text(
        '{"event": "valid"}\n{"event": invalid}\n',
        encoding="utf-8",
    )

    output_path = build_evaluation_dashboard(report_dir)

    content = output_path.read_text(encoding="utf-8")

    assert "Invalid JSON at line" in content
    assert "Valid records:" in content
    assert "Invalid records" in content
    assert "Line 2: invalid JSON" in content


def test_dashboard_escapes_html_and_supports_custom_output(
    tmp_path: Path,
) -> None:
    report_dir = tmp_path / "reports"
    _create_dashboard_artifacts(report_dir)

    rag_report_path = report_dir / "llm_answer_evaluation_report.json"
    rag_report = json.loads(rag_report_path.read_text(encoding="utf-8"))
    rag_report["limitations"] = ["<script>alert('unsafe')</script>"]
    _write_json(rag_report_path, rag_report)

    custom_output = tmp_path / "dashboard" / "index.html"

    output_path = build_evaluation_dashboard(
        report_dir,
        custom_output,
    )

    assert output_path == custom_output
    assert output_path.is_file()

    content = output_path.read_text(encoding="utf-8")

    assert "<script>alert('unsafe')</script>" not in content
    assert "&lt;script&gt;" in content
