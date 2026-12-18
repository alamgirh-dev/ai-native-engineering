# Architecture — AI Evaluation, Reliability & Observability

## 1. Architecture Overview

Phase 5 is a standalone Python-based evaluation, reliability, performance, and observability project.

Its implementation is organized into independent evaluation modules and report-producing workflows. Evaluation artifacts are persisted as JSON or JSONL files. A locally generated HTML dashboard reads these artifacts and presents their results.

The architecture separates:

- Dataset validation
- Retrieval evaluation
- RAG and answer evaluation
- Agent evaluation
- Security evaluation
- Performance measurement
- Observability
- Regression comparison
- Dashboard presentation

The project does not depend on source code or artifacts from previous roadmap phases.

## 2. High-Level Architecture

```text
                    Evaluation Datasets
                            |
             +--------------+--------------+
             |              |              |
             v              v              v
      Retrieval Eval   RAG/Answer Eval   Agent Eval
             |              |              |
             v              v              v
       Retrieval       Ragas + Ollama   Agent Metrics
       Metrics         Evaluation       and Cases
             |              |              |
             |              v              |
             |       Performance Data       |
             |              |              |
             +--------------+--------------+
                            |
                +-----------+-----------+
                |                       |
                v                       v
         Security Evaluation       Observability
                |                 Logs and Traces
                |                       |
                v                       v
          Security Report       JSONL Artifacts

     Baseline Evaluation Report + Candidate Report
                            |
                            v
                 Regression Comparison
                            |
                            v
                 Regression JSON Report

     Evaluation Reports + Logs + Traces + Regression
                            |
                            v
                  Dashboard Generator
                            |
                            v
               evaluation_dashboard.html
```

This diagram describes the independently implemented workflows and artifact relationships. It does not imply that every evaluator executes as part of one shared runtime.

## 3. Source Module Responsibilities

### 3.1 Dataset and Retrieval Evaluation

**Modules:**

- `evaluation_dataset.py`
- `evaluation_runner.py`
- `retrieval_metrics.py`
- `evaluation_report.py`
- `evaluation_pipeline.py`

Responsibilities:

- Load and validate evaluation datasets.
- Validate retrieval fixture structure and dataset compatibility.
- Execute synthetic retrieval evaluation.
- Calculate retrieval metrics.
- Serialize evaluation reports into JSON.

The baseline retrieval pipeline accepts synthetic retrieval fixtures.

### 3.2 RAG and Answer Evaluation

**Modules:**

- `answer_evaluation_dataset.py`
- `llm_answer_evaluation.py`

The answer dataset loader validates the dataset, retrieval fixture, and answer fixture before assembling case-level evaluation inputs.

The LLM evaluation module:

1. Loads the assembled evaluation dataset.
2. Converts evaluation cases into Ragas samples.
3. Configures the local Ollama LLM and embedding adapters.
4. Executes the configured Ragas metrics.
5. Evaluates citation correctness separately.
6. Evaluates expected versus actual answer behavior.
7. Aggregates metric results.
8. Records inference performance.
9. Persists the evaluation report.

Implemented Ragas metrics:

- Faithfulness
- Answer relevancy
- Context precision with reference
- Context recall

Additional custom measurements include:

- Citation precision
- Citation recall
- Citation F1
- Citation correctness rate
- Answer behavior accuracy
- Unexpected answer rate

Citation correctness is based on document identifier comparisons. It does not independently establish semantic evidence support.

### 3.3 Local Ollama Adapters

`llm_answer_evaluation.py` implements:

- `OllamaRagasLLM`
- `OllamaRagasEmbeddings`

Configured model defaults:

| Purpose | Model |
|---|---|
| Generation and evaluation | `granite3.3:2b` |
| Embeddings | `nomic-embed-text:v1.5` |

The adapters communicate with the local Ollama API and provide Ragas-compatible generation and embedding operations.

### 3.4 Performance Measurement

The `_PerformanceRecorder` records inference request information.

Recorded information includes:

- Request type
- Request success or failure
- Request latency
- Generation prompt tokens
- Generation completion tokens
- Aggregate request statistics

The evaluation report includes:

- Total evaluation duration
- Generation performance
- Embedding performance
- Token usage
- Request failure information
- Monetary cost measurement status

Monetary inference cost is not calculated when no local cost rate is configured.

### 3.5 Agent Evaluation

**Module:** `agent_evaluation.py`

The evaluator calculates:

- Task success rate
- Tool-call accuracy
- Workflow completion rate

Comparison is based on recorded evaluation cases:

- Expected versus actual JSON results
- Expected versus actual ordered tool calls and arguments
- Expected versus actual ordered workflow steps

These are deterministic baseline metrics using recorded cases. They do not establish production agent reliability.

### 3.6 Security Evaluation

**Module:** `security_evaluation.py`

Security evaluation covers three categories:

- Prompt injection
- Data leakage
- Permission boundary

The implementation evaluates recorded synthetic cases by checking protected data markers and declared forbidden actions.

The resulting report contains:

- Overall pass and failure counts
- Overall pass rate
- Per-category results
- Case-level outcomes
- Failure reasons
- Evaluation limitations

It does not execute attacks against a live agent.

### 3.7 Observability

**Module:** `observability.py`

The observability implementation provides:

- Structured JSON logging
- Local OpenTelemetry tracing
- JSONL span export
- Run counters
- Success and failure events
- Sensitive attribute-key redaction

Log records and trace records are persisted independently.

Available record formats include event information, run identifiers, timestamps, trace identifiers, span identifiers, status, attributes, and related metadata.

The current implementation has limitations in recursive sensitive-value redaction and consistent run correlation across operation spans.

### 3.8 Prompt and Model Regression

**Module:** `prompt_model_regression.py`

The regression evaluator compares two existing LLM evaluation reports:

- Baseline report
- Candidate report

It validates:

- Dataset identity and version
- Case ID coverage
- Metric definitions
- Case-level results

It reports:

- Model identity changes
- Retrieval fixture changes
- Answer fixture changes
- Aggregate metric deltas
- Case-level metric deltas
- Non-comparable metrics
- Known limitations

The comparison is descriptive. No automatic pass/fail threshold is configured.

The evaluation report schema does not record an independent prompt identity or prompt version.

## 4. Dashboard Architecture

**Module:** `evaluation_dashboard.py`

**Output:** `reports/evaluation_dashboard.html`

The dashboard loads six independent artifacts:

| Artifact | Dashboard section |
|---|---|
| `llm_answer_evaluation_report.json` | RAG Evaluation and Performance |
| `agent_evaluation_report.json` | Agent Evaluation |
| `security_evaluation_report.json` | Security Evaluation |
| `prompt_model_regression_report.json` | Prompt and Model Regression |
| `observability_test_logs.jsonl` | Structured Observability Logs |
| `observability_test_traces.jsonl` | Observability Traces |

The dashboard:

- Generates standalone HTML.
- Displays report metadata and summary metrics.
- Displays case-level results.
- Displays performance and token information.
- Displays regression comparisons.
- Displays log and trace records.
- Reports missing or invalid artifacts.
- Handles malformed JSONL records.
- Escapes displayed values as HTML.
- Displays unavailable measurements without converting them to zero.

The dashboard does not merge unrelated execution IDs or claim that independent evaluation artifacts belong to one shared runtime execution.

## 5. Artifact Lifecycle

```text
Dataset and Fixtures
        |
        v
Dataset Validation
        |
        v
Evaluation Execution
        |
        v
Metric Calculation
        |
        v
JSON Evaluation Reports
        |
        +----------------------+
        |                      |
        v                      v
Baseline/Candidate       Dashboard Input
        |                      |
        v                      |
Regression Comparison         |
        |                      |
        v                      |
Regression JSON Report        |
        |                      |
        +-----------+----------+
                    |
                    v
             HTML Dashboard
```

Observability logs and traces are additional independent Dashboard inputs.

## 6. Data and Evaluation Principles

- Evaluation datasets and baseline scenarios are synthetic.
- Evaluation outputs must retain their dataset and fixture identities.
- Missing values must not be interpreted as measured zero values.
- Citation correctness must remain distinct from semantic faithfulness.
- Model-based evaluation scores do not independently establish scientific accuracy.
- Agent and security evaluation limitations must remain visible.
- Failed evaluations must not be hidden.
- Comparison results must not invent unsupported regression thresholds.

## 7. Runtime and Dependency Considerations

The application uses Python modules and project-configured dependencies.

Ragas and LangChain interfaces are used for LLM evaluation. OpenTelemetry SDK components are used for local tracing. Ollama provides the configured local generation and embedding endpoints.

Optional dependencies and installation details are maintained in `pyproject.toml`.

The architecture documentation does not claim that unverified frameworks or external observability services are integrated.

## 8. Verification Architecture

Automated tests are maintained under `tests/`.

Verification covers:

- Dataset validation
- Retrieval metrics
- Evaluation reporting
- RAG and answer evaluation
- Performance recording
- Agent evaluation
- Security evaluation
- Structured logging and tracing
- Dashboard generation
- Prompt/model regression comparison

Final acceptance requires a complete project regression run and review of generated artifacts.

## 9. Known Limitations

- Evaluation inputs are synthetic.
- Agent evaluation uses recorded cases rather than live production execution.
- Security evaluation does not perform live attack testing.
- Citation matching does not independently establish semantic support.
- Recursive sensitive-value redaction is not implemented.
- Run correlation is not consistently available across all operation spans.
- Prompt identity is not present in the evaluation report schema.
- Regression thresholds are not configured.
- Monetary inference cost is unmeasured without a configured local rate.
- Ragas-based scores may vary between evaluation runs.

## 10. Project Isolation

This architecture belongs exclusively to Phase 5:

`projects/05-evaluation-reliability-observability`

All Phase 5 implementation, datasets, tests, reports, and documentation remain within this project.
