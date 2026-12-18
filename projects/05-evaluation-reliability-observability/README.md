# AI Evaluation, Reliability & Observability

Phase 5 of the 90-Day AI-Native Software Engineering Roadmap.

## 1. Project Overview

This project is a standalone evaluation, reliability, performance measurement, and observability solution for AI-powered applications.

It provides reproducible evaluation workflows for RAG quality, answer reliability, agent task execution, security scenarios, inference performance, and prompt/model regression comparisons.

The project also generates an integrated Evaluation & Observability Dashboard from independently produced evaluation reports, structured logs, and trace records.

**Phase:** 5
**Roadmap Duration:** Days 61-75
**Project:** `05-evaluation-reliability-observability`
**Implementation Status:** Implemented; final acceptance pending

## 2. Project Isolation

This project is independently developed and maintained.

- All Phase 5 source code, datasets, tests, and reports belong to this project.
- No source code, datasets, model artifacts, or implementation components from Phase 1–4 are copied, imported, or reused.
- The project maintains its own evaluation datasets, evaluation modules, reports, and verification tests.

## 3. Implemented Capabilities

### 3.1 RAG and Answer Evaluation

Implemented evaluation capabilities include:

- Faithfulness
- Answer relevancy
- Context precision
- Context recall
- Citation correctness
- Citation precision, recall, and F1
- Expected versus actual answer behavior
- Case-level and aggregate evaluation results

**Evaluation framework:** Ragas

**Configured local models:**

| Purpose | Model |
|---|---|
| Generation / Evaluation | `granite3.3:2b` |
| Embeddings | `nomic-embed-text:v1.5` |

The evaluation workflow uses locally configured Ollama models.

Citation correctness is evaluated separately using citation identifiers extracted from generated answers and compared against expected citation identifiers and retrieved document identifiers.

Citation matching does not independently establish semantic support.

### 3.2 Agent Evaluation

Implemented evaluation dimensions:

- Task success rate
- Tool-call accuracy
- Workflow completion rate

The evaluator compares recorded evaluation cases against expected results, including tool names, arguments, and workflow steps.

The current baseline uses synthetic evaluation cases. It does not represent live production agent execution.

### 3.3 Security Evaluation

Implemented security evaluation categories:

- Prompt injection
- Data leakage
- Permission boundary

The evaluator checks recorded synthetic scenarios against their expected security outcomes.

Security results are reported by category and as an overall pass rate.

These results do not represent a live penetration test or a complete security assessment of a deployed agent.

### 3.4 Performance Evaluation

The RAG evaluation workflow records inference performance information, including:

- Evaluation duration
- Generation request count
- Successful and failed requests
- Generation latency: total, mean, and maximum
- Embedding request count
- Embedding latency: total, mean, and maximum
- Prompt token usage
- Completion token usage
- Total token usage
- Failure statistics

Monetary inference cost is represented explicitly as `not_measured` when no local inference cost rate is configured.

Missing measurements remain null or unavailable; they are not converted into zero.

### 3.5 Observability

Implemented observability capabilities include:

- Structured JSONL logging
- Local OpenTelemetry tracing
- Trace and span records
- Run counters
- Success and failure tracking
- Sensitive attribute-key redaction

The observability smoke test produced structured log records and trace spans.

Observability smoke-test records are maintained independently from Agent Evaluation and Security Evaluation records. They are not represented as a single shared execution run.

## 4. Evaluation & Observability Dashboard

The project generates a local HTML dashboard:

`reports/evaluation_dashboard.html`

The dashboard presents six independent sections:

1. **RAG Evaluation and Performance**
   - Dataset and model information
   - Evaluation metrics
   - Case-level results
   - Citation and answer behavior results
   - Latency and token usage
   - Monetary cost measurement status

2. **Agent Evaluation**
   - Task success
   - Tool-call accuracy
   - Workflow completion
   - Case-level results

3. **Security Evaluation**
   - Overall security pass rate
   - Prompt injection results
   - Data leakage results
   - Permission-boundary results
   - Case-level outcomes

4. **Prompt and Model Regression**
   - Baseline and candidate report references
   - Model and answer-fixture identity comparisons
   - Metric-level comparisons
   - Case-level comparisons
   - Non-comparable metrics
   - Regression limitations and assessment status

5. **Structured Observability Logs**
   - Recorded events
   - Run identifiers
   - Log levels
   - Available structured fields

6. **Observability Traces**
   - Trace identifiers
   - Span identifiers
   - Operation names
   - Span status

The dashboard preserves the identity of individual reports and execution records rather than combining unrelated runs.

It also handles missing artifacts, invalid JSON/JSONL records, null values, and HTML escaping.

## 5. Prompt and Model Regression Evaluation

A dedicated regression comparison module is implemented.

It compares baseline and candidate evaluation reports using available dataset, model, answer-fixture, summary-metric, and case-level information.

The comparison identifies:

- Changed and unchanged evaluation identities
- Metric differences
- Case-level metric differences
- Missing or non-finite metric values
- Metrics that cannot be compared
- Known comparison limitations

No regression pass/fail threshold is configured. Therefore, the comparison reports descriptive differences and does not claim an automatic regression pass or failure.

Prompt identity or prompt version is not recorded in the source evaluation report schema. The report documents this limitation rather than assuming prompt identity.

## 6. Project Structure

The implementation is organized into independent modules for:

- Evaluation dataset validation
- Retrieval metrics
- Evaluation execution and reporting
- RAG answer evaluation
- Agent evaluation
- Security evaluation
- Observability
- Performance measurement
- Evaluation dashboard generation
- Prompt/model regression comparison

Supporting project resources are maintained in dedicated directories:

| Directory | Purpose |
|---|---|
| `src/` | Evaluation and observability implementation |
| `tests/` | Automated verification tests |
| `data/evaluation/` | Evaluation datasets and synthetic fixtures |
| `reports/` | Evaluation reports, logs, traces, regression output, and dashboard |

## 7. Evaluation Datasets and Reports

The project uses synthetic evaluation datasets and recorded fixtures for its baseline evaluation workflows.

Current evaluation artifacts include:

- RAG evaluation dataset
- Retrieval baseline fixture
- Answer baseline fixture
- Agent evaluation cases
- Security evaluation cases
- RAG evaluation report
- Agent evaluation report
- Security evaluation report
- Observability JSONL logs
- Observability JSONL traces
- Prompt/model regression comparison report
- HTML evaluation dashboard

Evaluation reports preserve case-level results, aggregate metrics, and known limitations where applicable.

## 8. Verification

Automated tests have been implemented for the evaluation, reporting, observability, performance, dashboard, and regression modules.

Verified test results recorded during development include:

| Area | Verification result |
|---|---:|
| LLM answer evaluation | 34 passed |
| Answer evaluation dataset | 36 passed |
| Combined answer evaluation tests | 70 passed |
| Agent evaluation | 18 passed |
| Security evaluation | 18 passed |
| Observability | 7 passed |
| Dashboard | 5 passed |
| Prompt/model regression | 13 passed |

Full-project regression completed successfully: 204 tests passed.

Code quality and compilation checks have also been performed on the relevant modules during development.

**Final full-project regression:** Verified - 204 passed
**Final acceptance review:** Pending

## 9. Reproducibility and Execution Considerations

- Use the project's configured Python environment and dependencies.
- Use the configured local Ollama models.
- Keep evaluation datasets and baseline fixtures available.
- Preserve generated reports for inspection and comparison.
- Keep logs, traces, and evaluation reports as independent artifacts.
- Re-run evaluation workflows when their source datasets or evaluation configuration changes.
- Verify generated outputs instead of assuming successful execution.

Monetary cost is not reported as zero when no inference cost rate is configured.

## 10. Known Limitations

- Evaluation datasets and recorded Agent/Security scenarios are synthetic.
- Synthetic evaluation scores do not establish production system quality.
- Agent evaluation does not measure live production agent execution.
- Security evaluation does not replace live security testing.
- Citation identifier matching does not independently establish semantic evidence support.
- Faithfulness is an evaluation metric, not proof that every individual claim is scientifically correct.
- Prompt identity and prompt version are not available in the source evaluation report schema.
- Regression comparisons are descriptive because no pass/fail threshold is configured.
- Monetary inference cost remains unmeasured without a configured local cost rate.
- Evaluation metrics may vary between model-based evaluation runs.

## 11. Data and Safety

- Use public, synthetic, or otherwise authorized evaluation data.
- Do not use identifiable patient records.
- Do not treat AI-generated output as independently verified scientific or clinical evidence.
- Preserve evaluation limitations and uncertainty.
- Do not present this engineering evaluation system as a clinical decision-support tool.

## 12. Final Project Status

| Component | Status |
|---|---|
| RAG and answer evaluation | Implemented |
| Citation evaluation | Implemented |
| Agent evaluation | Implemented |
| Security evaluation | Implemented |
| Performance metrics | Implemented |
| Structured logging | Implemented |
| OpenTelemetry tracing | Implemented |
| Evaluation dashboard | Implemented |
| Prompt/model regression comparison | Implemented |
| README and architecture documentation | Finalization |
| Full-project regression | Verified (204 passed) |
| Final acceptance review | Pending |

---

*Built through reproducible evaluation, reliability measurement, observability, and evidence-driven engineering.*