from __future__ import annotations

import html
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPORT_ARTIFACTS = {
    "rag": "llm_answer_evaluation_report.json",
    "agent": "agent_evaluation_report.json",
    "security": "security_evaluation_report.json",
    "regression": "prompt_model_regression_report.json",
    "logs": "observability_test_logs.jsonl",
    "traces": "observability_test_traces.jsonl",
}


def _escape(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _format_value(value: Any) -> str:
    if value is None:
        return "Not available"

    if isinstance(value, (dict, list)):
        return json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
        )

    return str(value)


def _render_mapping_table(data: dict[str, Any]) -> str:
    rows = [{"Field": key, "Value": value} for key, value in data.items()]
    return _render_table(rows)


def _render_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return '<p class="empty">No records available.</p>'

    columns: list[str] = []

    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)

    header = "".join(f"<th>{_escape(column)}</th>" for column in columns)

    body_rows: list[str] = []

    for row in rows:
        cells = "".join(
            f"<td><pre>{_escape(_format_value(row.get(column)))}</pre></td>" for column in columns
        )
        body_rows.append(f"<tr>{cells}</tr>")

    return (
        '<div class="table-container"><table>'
        f"<thead><tr>{header}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table></div>"
    )


def _render_list(items: Any) -> str:
    if not isinstance(items, list) or not items:
        return '<p class="empty">No limitations recorded.</p>'

    entries = "".join(f"<li>{_escape(item)}</li>" for item in items)
    return f"<ul>{entries}</ul>"


def _load_json_report(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        content = path.read_text(encoding="utf-8")
        report = json.loads(content)
    except OSError as exc:
        return None, str(exc)
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON at line {exc.lineno}, column {exc.colno}."

    if not isinstance(report, dict):
        return None, "Report root must be a JSON object."

    return report, None


def _load_jsonl(
    path: Path,
) -> tuple[list[dict[str, Any]], list[str], str | None]:
    try:
        content = path.read_text(encoding="utf-8")
    except OSError as exc:
        return [], [], str(exc)

    records: list[dict[str, Any]] = []
    errors: list[str] = []

    for line_number, line in enumerate(content.splitlines(), start=1):
        if not line.strip():
            continue

        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"Line {line_number}: invalid JSON ({exc.msg}).")
            continue

        if not isinstance(record, dict):
            errors.append(f"Line {line_number}: record must be a JSON object.")
            continue

        records.append(record)

    return records, errors, None


def _render_performance(performance: Any) -> str:
    if not isinstance(performance, dict):
        return '<p class="empty">Performance data unavailable.</p>'

    parts: list[str] = []

    evaluation_duration = performance.get("evaluation_duration_ms")

    parts.append("<h3>Evaluation duration</h3>")
    parts.append(_render_mapping_table({"evaluation_duration_ms": evaluation_duration}))

    for request_type in ("generation", "embedding"):
        section = performance.get(request_type)

        parts.append(f"<h3>{_escape(request_type.title())} requests</h3>")

        if not isinstance(section, dict):
            parts.append('<p class="empty">Request data unavailable.</p>')
            continue

        summary = section.get("summary")

        if isinstance(summary, dict):
            parts.append("<h4>Summary</h4>")
            parts.append(_render_mapping_table(summary))

        requests = section.get("requests")

        if isinstance(requests, list):
            valid_requests = [item for item in requests if isinstance(item, dict)]
            parts.append("<h4>Request details</h4>")
            parts.append(_render_table(valid_requests))

    cost = performance.get("monetary_cost")

    if isinstance(cost, dict):
        parts.append("<h3>Monetary cost</h3>")
        parts.append(_render_mapping_table(cost))

    return "".join(parts)


def _render_report_section(
    title: str,
    report: dict[str, Any] | None,
    error: str | None,
    section_id: str,
) -> str:
    parts = [
        f'<section id="{_escape(section_id)}">',
        f"<h2>{_escape(title)}</h2>",
    ]

    if error is not None:
        parts.append(f'<p class="warning">Artifact unavailable: {_escape(error)}</p>')
        parts.append("</section>")
        return "".join(parts)

    if report is None:
        parts.append('<p class="empty">No report available.</p></section>')
        return "".join(parts)

    metadata_fields = (
        "evaluation_type",
        "dataset_metadata",
        "models",
        "metric_names",
        "custom_metric_names",
        "category_names",
        "report_path",
    )

    metadata = {key: report[key] for key in metadata_fields if key in report}

    if metadata:
        parts.append("<h3>Evaluation metadata</h3>")
        parts.append(_render_mapping_table(metadata))

    summary = report.get("summary")

    if isinstance(summary, dict):
        parts.append("<h3>Summary metrics</h3>")

        scalar_summary = {
            key: value for key, value in summary.items() if not isinstance(value, dict)
        }

        if scalar_summary:
            parts.append(_render_mapping_table(scalar_summary))

        category_results = summary.get("category_results")

        if isinstance(category_results, dict):
            parts.append("<h3>Category results</h3>")

            for category, result in category_results.items():
                parts.append(f"<h4>{_escape(category)}</h4>")

                if isinstance(result, dict):
                    parts.append(_render_mapping_table(result))

    if "performance" in report:
        parts.append("<h3>Performance metrics</h3>")
        parts.append(_render_performance(report["performance"]))

    case_results = report.get("case_results")

    if isinstance(case_results, list):
        valid_cases = [case for case in case_results if isinstance(case, dict)]

        parts.append("<h3>Case-level results</h3>")
        parts.append(_render_table(valid_cases))

    if "limitations" in report:
        parts.append("<h3>Evaluation limitations</h3>")
        parts.append(_render_list(report["limitations"]))

    parts.append("</section>")
    return "".join(parts)


def _render_regression_section(
    report: dict[str, Any] | None,
    error: str | None,
) -> str:
    parts = [
        '<section id="regression">',
        "<h2>Prompt and Model Regression</h2>",
    ]

    if error is not None:
        parts.append(f'<p class="warning">Artifact unavailable: {_escape(error)}</p>')
        parts.append("</section>")
        return "".join(parts)

    if report is None:
        parts.append('<p class="empty">No regression report available.</p></section>')
        return "".join(parts)

    metadata_fields = (
        "evaluation_type",
        "comparison_status",
        "regression_verdict",
        "dataset",
        "baseline_report_path",
        "candidate_report_path",
        "report_path",
    )

    metadata = {key: report[key] for key in metadata_fields if key in report}

    parts.append("<h3>Comparison overview</h3>")
    parts.append(_render_mapping_table(metadata))

    identities = report.get("identity_comparisons")

    if isinstance(identities, dict):
        parts.append("<h3>Identity comparisons</h3>")
        parts.append(_render_mapping_table(identities))

    metric_comparisons = report.get("summary_metric_comparisons")

    if isinstance(metric_comparisons, dict):
        parts.append("<h3>Aggregate metric comparisons</h3>")

        metric_rows = [
            {"metric": metric, **comparison}
            for metric, comparison in metric_comparisons.items()
            if isinstance(comparison, dict)
        ]

        parts.append(_render_table(metric_rows))

    case_comparisons = report.get("case_comparisons")

    if isinstance(case_comparisons, list):
        parts.append("<h3>Case-level comparisons</h3>")

        case_rows: list[dict[str, Any]] = []

        for case in case_comparisons:
            if not isinstance(case, dict):
                continue

            case_id = case.get("case_id")
            field_comparisons = case.get("field_comparisons")

            if not isinstance(field_comparisons, dict):
                continue

            for field_name, comparison in field_comparisons.items():
                row = {
                    "case_id": case_id,
                    "field": field_name,
                }

                if isinstance(comparison, dict):
                    row.update(comparison)
                else:
                    row["comparison"] = comparison

                case_rows.append(row)

        parts.append(_render_table(case_rows))

    parts.append("<h3>Non-comparable metrics</h3>")
    parts.append(_render_list(report.get("not_comparable_metrics", [])))

    parts.append("<h3>Limitations</h3>")
    parts.append(_render_list(report.get("limitations", [])))

    parts.append("</section>")
    return "".join(parts)


def _render_jsonl_section(
    title: str,
    records: list[dict[str, Any]],
    errors: list[str],
    error: str | None,
    section_id: str,
) -> str:
    parts = [
        f'<section id="{_escape(section_id)}">',
        f"<h2>{_escape(title)}</h2>",
    ]

    if error is not None:
        parts.append(f'<p class="warning">Artifact unavailable: {_escape(error)}</p>')
    else:
        parts.append(f"<p>Valid records: <strong>{len(records)}</strong></p>")
        parts.append(_render_table(records))

        if errors:
            parts.append("<h3>Invalid records</h3>")
            parts.append(_render_list(errors))

    parts.append("</section>")
    return "".join(parts)


def build_evaluation_dashboard(
    report_dir: str | Path = "reports",
    output_path: str | Path | None = None,
) -> Path:
    """Build a standalone dashboard from evaluation and observability artifacts."""

    report_location = Path(report_dir).expanduser()

    if output_path is None:
        destination = report_location / "evaluation_dashboard.html"
    else:
        destination = Path(output_path).expanduser()

    json_reports: dict[str, dict[str, Any] | None] = {}
    json_errors: dict[str, str | None] = {}

    for key in ("rag", "agent", "security"):
        artifact_path = report_location / REPORT_ARTIFACTS[key]

        report, error = _load_json_report(artifact_path)

        json_reports[key] = report
        json_errors[key] = error
    regression_report, regression_error = _load_json_report(
        report_location / REPORT_ARTIFACTS["regression"]
    )

    logs, log_errors, log_error = _load_jsonl(report_location / REPORT_ARTIFACTS["logs"])

    traces, trace_errors, trace_error = _load_jsonl(report_location / REPORT_ARTIFACTS["traces"])

    sections = [
        _render_report_section(
            "RAG Evaluation and Performance",
            json_reports["rag"],
            json_errors["rag"],
            "rag",
        ),
        _render_report_section(
            "Agent Evaluation",
            json_reports["agent"],
            json_errors["agent"],
            "agent",
        ),
        _render_report_section(
            "Security Evaluation",
            json_reports["security"],
            json_errors["security"],
            "security",
        ),
        _render_regression_section(
            regression_report,
            regression_error,
        ),
        _render_jsonl_section(
            "Structured Observability Logs",
            logs,
            log_errors,
            log_error,
            "logs",
        ),
        _render_jsonl_section(
            "Observability Traces",
            traces,
            trace_errors,
            trace_error,
            "traces",
        ),
    ]

    generated_at = datetime.now(UTC).isoformat()

    navigation = "".join(
        f'<a href="#{section_id}">{label}</a>'
        for section_id, label in (
            ("rag", "RAG"),
            ("agent", "Agent"),
            ("security", "Security"),
            ("regression", "Regression"),
            ("logs", "Logs"),
            ("traces", "Traces"),
        )
    )

    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Evaluation and Observability Dashboard</title>
<style>
:root {{
    color-scheme: light;
    font-family: Arial, sans-serif;
    background: #f5f7fa;
    color: #202938;
}}
body {{
    margin: 0;
    padding: 24px;
}}
header, section {{
    max-width: 1400px;
    margin: 0 auto 20px;
    padding: 24px;
    background: white;
    border: 1px solid #dfe4eb;
    border-radius: 10px;
}}
h1, h2, h3, h4 {{
    color: #202938;
}}
nav {{
    display: flex;
    flex-wrap: wrap;
    gap: 16px;
    margin-top: 18px;
}}
nav a {{
    color: #1558a6;
    text-decoration: none;
    font-weight: bold;
}}
.table-container {{
    overflow-x: auto;
    margin: 12px 0 24px;
}}
table {{
    border-collapse: collapse;
    width: 100%;
    font-size: 13px;
}}
th, td {{
    padding: 10px;
    border: 1px solid #dfe4eb;
    text-align: left;
    vertical-align: top;
}}
th {{
    background: #edf1f6;
}}
pre {{
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    font-family: Consolas, monospace;
    margin: 0;
    max-width: 420px;
}}
.warning {{
    padding: 12px;
    background: #fff4e5;
    border: 1px solid #f0d5ac;
    border-radius: 6px;
}}
.empty {{
    color: #667085;
    font-style: italic;
}}
li {{
    margin: 7px 0;
}}
.meta {{
    color: #667085;
    font-size: 13px;
}}
@media (max-width: 700px) {{
    body {{ padding: 10px; }}
    header, section {{ padding: 14px; }}
}}
</style>
</head>
<body>
<header>
    <h1>Evaluation and Observability Dashboard</h1>
    <p class="meta">Generated at: {_escape(generated_at)}</p>
    <p>
        Each section represents its own evaluation or observability artifact.
        Separate runs and identifiers are not combined.
    </p>
    <nav>{navigation}</nav>
</header>
{"".join(sections)}
</body>
</html>
"""

    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            document,
            encoding="utf-8",
            newline="\n",
        )
    except OSError as exc:
        raise RuntimeError(f"Unable to write evaluation dashboard: {destination}") from exc

    return destination
