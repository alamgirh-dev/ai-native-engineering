from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from time import perf_counter_ns
from typing import Any
from uuid import uuid4

try:
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
    from opentelemetry.sdk.trace.export import (
        SimpleSpanProcessor,
        SpanExporter,
        SpanExportResult,
    )
    from opentelemetry.trace import Status, StatusCode

except ImportError as exc:
    raise ImportError(
        "OpenTelemetry is required. Install the project extra with "
        '`python -m pip install -e ".[opentelemetry]"`.'
    ) from exc


_SENSITIVE_KEY_PARTS = (
    "password",
    "secret",
    "authorization",
    "credential",
    "api_key",
    "apikey",
    "access_token",
)


def _require_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{field}' must be a non-empty string.")

    return value.strip()


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value

    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)

    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]

    return str(value)


def _safe_attributes(
    attributes: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if attributes is None:
        return {}

    if not isinstance(attributes, Mapping):
        raise ValueError("'attributes' must be a mapping.")

    result: dict[str, Any] = {}

    for key, value in attributes.items():
        name = _require_text(key, "attribute key")

        if any(part in name.lower() for part in _SENSITIVE_KEY_PARTS):
            result[name] = "[REDACTED]"
        else:
            safe_value = _json_safe(value)

            if isinstance(safe_value, (dict, list)):
                safe_value = json.dumps(
                    safe_value,
                    ensure_ascii=False,
                    allow_nan=False,
                )

            result[name] = safe_value

    return result


class StructuredJsonFormatter(logging.Formatter):
    """Format log records as structured JSON."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(
                record.created,
                UTC,
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "event": getattr(record, "event", None),
            "run_id": getattr(record, "run_id", None),
            "attributes": _safe_attributes(getattr(record, "attributes", {})),
        }

        if record.exc_info:
            payload["exception_type"] = record.exc_info[0].__name__

        return json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
        )


class JsonlSpanExporter(SpanExporter):
    """Persist OpenTelemetry spans as JSON Lines."""

    def __init__(self, output_path: str | Path) -> None:
        self.output_path = Path(output_path).expanduser()
        self.output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        self._lock = Lock()
        self._closed = False

    @staticmethod
    def _serialize_span(span: ReadableSpan) -> dict[str, Any]:
        context = span.context
        parent = span.parent

        events = [
            {
                "name": event.name,
                "timestamp_unix_nano": event.timestamp,
                "attributes": _safe_attributes(event.attributes),
            }
            for event in span.events
        ]

        return {
            "name": span.name,
            "trace_id": (f"{context.trace_id:032x}" if context else None),
            "span_id": (f"{context.span_id:016x}" if context else None),
            "parent_span_id": (f"{parent.span_id:016x}" if parent else None),
            "start_time_unix_nano": span.start_time,
            "end_time_unix_nano": span.end_time,
            "status": span.status.status_code.name,
            "status_description": span.status.description,
            "attributes": _safe_attributes(span.attributes),
            "events": events,
            "resource": _safe_attributes(span.resource.attributes),
        }

    def export(
        self,
        spans: Sequence[ReadableSpan],
    ) -> SpanExportResult:
        with self._lock:
            if self._closed:
                return SpanExportResult.FAILURE

            try:
                with self.output_path.open(
                    "a",
                    encoding="utf-8",
                ) as output_file:
                    for span in spans:
                        record = self._serialize_span(span)

                        output_file.write(
                            json.dumps(
                                record,
                                ensure_ascii=False,
                                allow_nan=False,
                            )
                            + "\n"
                        )

                return SpanExportResult.SUCCESS

            except (OSError, TypeError, ValueError):
                return SpanExportResult.FAILURE

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return not self._closed

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True


class Observability:
    """Local tracing, structured logging, and run monitoring."""

    def __init__(
        self,
        *,
        log_path: str | Path = "logs/observability.jsonl",
        trace_path: str | Path = "traces/observability.jsonl",
        service_name: str = "phase5-evaluation",
    ) -> None:
        service_name = _require_text(
            service_name,
            "service_name",
        )

        resolved_log_path = Path(log_path).expanduser().resolve()
        resolved_trace_path = Path(trace_path).expanduser().resolve()

        if resolved_log_path == resolved_trace_path:
            raise ValueError("Log and trace output paths must be different.")

        resolved_log_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        resolved_trace_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.logger = logging.getLogger(f"phase5.observability.{uuid4().hex}")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False

        self._handler = logging.FileHandler(
            resolved_log_path,
            encoding="utf-8",
        )
        self._handler.setFormatter(StructuredJsonFormatter())
        self.logger.addHandler(self._handler)

        self.exporter = JsonlSpanExporter(resolved_trace_path)

        self.provider = TracerProvider(resource=Resource.create({"service.name": service_name}))

        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))

        self.tracer = self.provider.get_tracer("phase5.observability")

        self._lock = Lock()
        self._closed = False

        self._metrics = {
            "total_runs": 0,
            "successful_runs": 0,
            "failed_runs": 0,
            "active_runs": 0,
        }

    def log_event(
        self,
        event: str,
        *,
        run_id: str | None = None,
        attributes: Mapping[str, Any] | None = None,
        level: int = logging.INFO,
    ) -> None:
        event = _require_text(event, "event")

        if self._closed:
            raise RuntimeError("Observability has already been shut down.")

        self.logger.log(
            level,
            event,
            extra={
                "event": event,
                "run_id": run_id,
                "attributes": _safe_attributes(attributes),
            },
        )

    @contextmanager
    def start_run(
        self,
        run_id: str | None = None,
        *,
        attributes: Mapping[str, Any] | None = None,
    ) -> Iterator[str]:
        if self._closed:
            raise RuntimeError("Observability has already been shut down.")

        resolved_run_id = uuid4().hex if run_id is None else _require_text(run_id, "run_id")

        safe_attributes = _safe_attributes(attributes)

        with self._lock:
            self._metrics["total_runs"] += 1
            self._metrics["active_runs"] += 1

        started_at = perf_counter_ns()
        outcome = "failed"

        try:
            with self.tracer.start_as_current_span("agent.run") as span:
                span.set_attribute("run.id", resolved_run_id)
                span.set_attributes(safe_attributes)

                self.log_event(
                    "run_started",
                    run_id=resolved_run_id,
                    attributes=safe_attributes,
                )

                try:
                    yield resolved_run_id

                except Exception as exc:
                    span.set_attribute("run.status", "failed")
                    span.set_attribute(
                        "error.type",
                        type(exc).__name__,
                    )
                    span.set_status(
                        Status(
                            StatusCode.ERROR,
                            type(exc).__name__,
                        )
                    )

                    self.log_event(
                        "run_failed",
                        run_id=resolved_run_id,
                        attributes={
                            "failure_type": type(exc).__name__,
                        },
                        level=logging.ERROR,
                    )
                    raise

                else:
                    outcome = "success"
                    span.set_attribute("run.status", "success")

                finally:
                    duration_ms = (perf_counter_ns() - started_at) / 1_000_000

                    span.set_attribute(
                        "run.duration_ms",
                        duration_ms,
                    )

        finally:
            duration_ms = (perf_counter_ns() - started_at) / 1_000_000

            with self._lock:
                self._metrics["active_runs"] -= 1

                if outcome == "success":
                    self._metrics["successful_runs"] += 1
                else:
                    self._metrics["failed_runs"] += 1

            if outcome == "success":
                self.log_event(
                    "run_completed",
                    run_id=resolved_run_id,
                    attributes={"duration_ms": duration_ms},
                )

    @contextmanager
    def trace_operation(
        self,
        operation_name: str,
        *,
        attributes: Mapping[str, Any] | None = None,
        run_id: str | None = None,
    ) -> Iterator[Any]:
        operation_name = _require_text(
            operation_name,
            "operation_name",
        )

        safe_attributes = _safe_attributes(attributes)

        if self._closed:
            raise RuntimeError("Observability has already been shut down.")

        started_at = perf_counter_ns()

        with self.tracer.start_as_current_span(operation_name) as span:
            span.set_attributes(safe_attributes)

            self.log_event(
                "operation_started",
                run_id=run_id,
                attributes={"operation": operation_name},
            )

            try:
                yield span

            except Exception as exc:
                self.log_event(
                    "operation_failed",
                    run_id=run_id,
                    attributes={
                        "operation": operation_name,
                        "failure_type": type(exc).__name__,
                    },
                    level=logging.ERROR,
                )
                raise

            else:
                self.log_event(
                    "operation_completed",
                    run_id=run_id,
                    attributes={
                        "operation": operation_name,
                        "duration_ms": (perf_counter_ns() - started_at) / 1_000_000,
                    },
                )

    def metrics_snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self._metrics)

    def shutdown(self) -> None:
        if self._closed:
            return

        self.provider.force_flush()
        self.provider.shutdown()

        self.logger.removeHandler(self._handler)
        self._handler.close()

        self._closed = True

    def __enter__(self) -> Observability:
        if self._closed:
            raise RuntimeError("Observability has already been shut down.")

        return self

    def __exit__(
        self,
        exc_type: Any,
        exc_value: Any,
        traceback: Any,
    ) -> None:
        self.shutdown()
