from __future__ import annotations

import json
from pathlib import Path

import pytest
from opentelemetry.trace import StatusCode

from ai_evaluation_reliability_observability.observability import (
    Observability,
)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_successful_run_persists_logs_and_nested_spans(
    tmp_path: Path,
) -> None:
    log_path = tmp_path / "logs.jsonl"
    trace_path = tmp_path / "traces.jsonl"

    with Observability(
        log_path=log_path,
        trace_path=trace_path,
    ) as observer:
        with observer.start_run("OBS-001"):
            with observer.trace_operation(
                "retrieval",
                attributes={"document_count": 2},
                run_id="OBS-001",
            ):
                pass

        metrics = observer.metrics_snapshot()

    logs = _read_jsonl(log_path)
    spans = _read_jsonl(trace_path)

    assert metrics == {
        "total_runs": 1,
        "successful_runs": 1,
        "failed_runs": 0,
        "active_runs": 0,
    }

    assert {log["event"] for log in logs} >= {
        "run_started",
        "operation_started",
        "operation_completed",
        "run_completed",
    }

    run_span = next(span for span in spans if span["name"] == "agent.run")
    operation_span = next(span for span in spans if span["name"] == "retrieval")

    assert run_span["status"] == "UNSET"
    assert operation_span["parent_span_id"] == run_span["span_id"]
    assert operation_span["trace_id"] == run_span["trace_id"]


def test_failed_run_updates_metrics_and_trace_status(
    tmp_path: Path,
) -> None:
    log_path = tmp_path / "logs.jsonl"
    trace_path = tmp_path / "traces.jsonl"

    with Observability(
        log_path=log_path,
        trace_path=trace_path,
    ) as observer:
        with pytest.raises(RuntimeError, match="synthetic failure"):
            with observer.start_run("OBS-FAIL"):
                raise RuntimeError("synthetic failure")

        metrics = observer.metrics_snapshot()

    logs = _read_jsonl(log_path)
    spans = _read_jsonl(trace_path)

    assert metrics == {
        "total_runs": 1,
        "successful_runs": 0,
        "failed_runs": 1,
        "active_runs": 0,
    }

    assert any(log["event"] == "run_failed" for log in logs)

    run_span = next(span for span in spans if span["name"] == "agent.run")

    assert run_span["status"] == StatusCode.ERROR.name
    assert run_span["attributes"]["run.status"] == "failed"


def test_sensitive_attributes_are_redacted_from_logs_and_traces(
    tmp_path: Path,
) -> None:
    log_path = tmp_path / "logs.jsonl"
    trace_path = tmp_path / "traces.jsonl"
    secret = "SYNTHETIC_SECRET_DO_NOT_LEAK"

    with Observability(
        log_path=log_path,
        trace_path=trace_path,
    ) as observer:
        with observer.start_run(
            "OBS-REDACTION",
            attributes={
                "access_token": secret,
                "task": "security_test",
            },
        ):
            pass

    log_content = log_path.read_text(encoding="utf-8")
    trace_content = trace_path.read_text(encoding="utf-8")

    assert secret not in log_content
    assert secret not in trace_content

    logs = _read_jsonl(log_path)
    spans = _read_jsonl(trace_path)

    assert any(log["attributes"].get("access_token") == "[REDACTED]" for log in logs)

    run_span = next(span for span in spans if span["name"] == "agent.run")

    assert run_span["attributes"]["access_token"] == "[REDACTED]"


def test_operation_failure_is_logged(
    tmp_path: Path,
) -> None:
    log_path = tmp_path / "logs.jsonl"
    trace_path = tmp_path / "traces.jsonl"

    with Observability(
        log_path=log_path,
        trace_path=trace_path,
    ) as observer:
        with pytest.raises(ValueError, match="retrieval failed"):
            with observer.start_run("OBS-OP-FAIL"):
                with observer.trace_operation(
                    "retrieval",
                    run_id="OBS-OP-FAIL",
                ):
                    raise ValueError("retrieval failed")

        metrics = observer.metrics_snapshot()

    logs = _read_jsonl(log_path)

    assert metrics["failed_runs"] == 1
    assert any(log["event"] == "operation_failed" for log in logs)
    assert any(log["event"] == "run_failed" for log in logs)


def test_multiple_runs_update_monitoring_counters(
    tmp_path: Path,
) -> None:
    with Observability(
        log_path=tmp_path / "logs.jsonl",
        trace_path=tmp_path / "traces.jsonl",
    ) as observer:
        with observer.start_run("OBS-001"):
            pass

        with observer.start_run("OBS-002"):
            pass

        with pytest.raises(RuntimeError):
            with observer.start_run("OBS-003"):
                raise RuntimeError("synthetic failure")

        metrics = observer.metrics_snapshot()

    assert metrics == {
        "total_runs": 3,
        "successful_runs": 2,
        "failed_runs": 1,
        "active_runs": 0,
    }


def test_rejects_identical_log_and_trace_paths(
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "observability.jsonl"

    with pytest.raises(ValueError, match="must be different"):
        Observability(
            log_path=output_path,
            trace_path=output_path,
        )


def test_logging_after_shutdown_is_rejected(
    tmp_path: Path,
) -> None:
    observer = Observability(
        log_path=tmp_path / "logs.jsonl",
        trace_path=tmp_path / "traces.jsonl",
    )

    observer.shutdown()

    with pytest.raises(RuntimeError, match="shut down"):
        observer.log_event("late_event")
