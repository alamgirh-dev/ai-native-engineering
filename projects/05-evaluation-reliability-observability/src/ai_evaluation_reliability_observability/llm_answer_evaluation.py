from __future__ import annotations

import asyncio
import json
import math
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from threading import Lock
from time import perf_counter_ns
from typing import Any

from langchain_core.outputs import Generation, LLMResult
from langchain_core.prompt_values import PromptValue
from ragas import evaluate
from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
from ragas.embeddings import BaseRagasEmbeddings
from ragas.llms import BaseRagasLLM
from ragas.metrics import (
    AnswerRelevancy,
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
)
from ragas.run_config import RunConfig

from .answer_evaluation_dataset import (
    load_answer_evaluation_dataset,
)

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_GENERATION_MODEL = "granite3.3:2b"
DEFAULT_EMBEDDING_MODEL = "nomic-embed-text:v1.5"


def _non_negative_int(value: Any) -> int | None:
    """Return a valid non-negative integer or None."""

    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None

    return value


class _PerformanceRecorder:
    """Thread-safe recorder for inference request performance."""

    def __init__(self) -> None:
        self._records: list[dict[str, Any]] = []
        self._lock = Lock()

    def record(
        self,
        request_type: str,
        started_at_ns: int,
        *,
        success: bool,
        response: dict[str, Any] | None = None,
        error: Exception | None = None,
    ) -> None:
        record: dict[str, Any] = {
            "request_type": request_type,
            "success": success,
            "latency_ms": (perf_counter_ns() - started_at_ns) / 1_000_000,
            "prompt_tokens": None,
            "completion_tokens": None,
        }

        if response is not None and request_type == "generation":
            record["prompt_tokens"] = _non_negative_int(response.get("prompt_eval_count"))
            record["completion_tokens"] = _non_negative_int(response.get("eval_count"))

        if error is not None:
            record["error_type"] = type(error).__name__

        with self._lock:
            self._records.append(record)

    def snapshot(self) -> dict[str, Any]:
        """Return an independent performance summary and request history."""

        with self._lock:
            records = [dict(record) for record in self._records]

        successful = [record for record in records if record["success"]]

        failed = [record for record in records if not record["success"]]

        all_latencies = [record["latency_ms"] for record in records]

        successful_latencies = [record["latency_ms"] for record in successful]

        failed_latencies = [record["latency_ms"] for record in failed]

        def token_total(field_name: str) -> int | None:
            if not successful:
                return None

            values = [record[field_name] for record in successful]

            if any(value is None for value in values):
                return None

            return sum(values)

        prompt_tokens = token_total("prompt_tokens")
        completion_tokens = token_total("completion_tokens")

        summary = {
            "request_count": len(records),
            "successful_requests": len(successful),
            "failed_requests": len(failed),
            "total_latency_ms": sum(all_latencies),
            "mean_latency_ms": (mean(all_latencies) if all_latencies else None),
            "max_latency_ms": (max(all_latencies) if all_latencies else None),
            "successful_latency_ms": sum(successful_latencies),
            "failed_latency_ms": sum(failed_latencies),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": (
                prompt_tokens + completion_tokens
                if prompt_tokens is not None and completion_tokens is not None
                else None
            ),
        }

        return {
            "summary": summary,
            "requests": records,
        }


def _post_json(
    base_url: str,
    endpoint: str,
    payload: dict[str, Any],
    timeout: int,
) -> dict[str, Any]:
    """Send a JSON POST request to the local Ollama API."""

    request = urllib.request.Request(
        url=f"{base_url.rstrip('/')}{endpoint}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=timeout,
        ) as response:
            result = json.loads(response.read().decode("utf-8"))

    except urllib.error.HTTPError as error:
        details = error.read().decode(
            "utf-8",
            errors="replace",
        )

        raise RuntimeError(f"Ollama API returned HTTP {error.code}: {details}") from error

    except urllib.error.URLError as error:
        raise RuntimeError(f"Cannot connect to Ollama at {base_url}: {error.reason}") from error

    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise RuntimeError(f"Invalid JSON response from Ollama endpoint {endpoint}.") from error

    if not isinstance(result, dict):
        raise RuntimeError(f"Invalid Ollama response from {endpoint}.")

    return result


@dataclass
class OllamaRagasLLM(BaseRagasLLM):
    """Ragas-compatible LLM adapter for local Ollama models."""

    model: str = DEFAULT_GENERATION_MODEL
    base_url: str = DEFAULT_OLLAMA_URL
    timeout: int = 180

    performance: _PerformanceRecorder = field(
        default_factory=_PerformanceRecorder,
        init=False,
        repr=False,
    )

    def _generate_once(
        self,
        prompt: str,
        temperature: float,
        stop: list[str] | None,
    ) -> dict[str, Any]:
        options: dict[str, Any] = {
            "temperature": temperature,
        }

        if stop:
            options["stop"] = stop

        started_at = perf_counter_ns()

        try:
            result = _post_json(
                base_url=self.base_url,
                endpoint="/api/generate",
                timeout=self.timeout,
                payload={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": options,
                },
            )

            generated_text = result.get("response")

            if not isinstance(generated_text, str) or not generated_text.strip():
                raise RuntimeError(f"Ollama model '{self.model}' returned an empty response.")

        except Exception as error:
            self.performance.record(
                "generation",
                started_at,
                success=False,
                error=error,
            )
            raise

        self.performance.record(
            "generation",
            started_at,
            success=True,
            response=result,
        )

        return result

    def generate_text(
        self,
        prompt: PromptValue,
        n: int = 1,
        temperature: float = 0.01,
        stop: list[str] | None = None,
        callbacks: Any = None,
    ) -> LLMResult:
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("n must be at least 1 and a positive integer.")

        prompt_text = prompt.to_string()
        generations: list[Generation] = []

        for _ in range(n):
            result = self._generate_once(
                prompt=prompt_text,
                temperature=temperature,
                stop=stop,
            )

            generated_text = result["response"]

            generations.append(
                Generation(
                    text=generated_text,
                    generation_info={
                        "done": result.get("done") is True,
                        "done_reason": result.get("done_reason"),
                        "model": result.get("model"),
                    },
                )
            )

        return LLMResult(
            generations=[generations],
            llm_output={
                "model_name": self.model,
                "provider": "ollama",
            },
        )

    async def agenerate_text(
        self,
        prompt: PromptValue,
        n: int = 1,
        temperature: float | None = 0.01,
        stop: list[str] | None = None,
        callbacks: Any = None,
    ) -> LLMResult:
        resolved_temperature = self.get_temperature(n) if temperature is None else temperature

        return await asyncio.to_thread(
            self.generate_text,
            prompt,
            n,
            resolved_temperature,
            stop,
            callbacks,
        )

    def is_finished(self, response: LLMResult) -> bool:
        if not response.generations:
            return False

        return all(
            generation.generation_info is not None
            and generation.generation_info.get("done") is True
            for generation in response.generations[0]
        )


class OllamaRagasEmbeddings(BaseRagasEmbeddings):
    """Ragas-compatible embedding adapter for local Ollama models."""

    def __init__(
        self,
        model: str = DEFAULT_EMBEDDING_MODEL,
        base_url: str = DEFAULT_OLLAMA_URL,
        timeout: int = 180,
    ) -> None:
        super().__init__()

        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self.performance = _PerformanceRecorder()

    def _embed_many(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        if not texts:
            return []

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Embedding inputs must be non-empty strings.")

        started_at = perf_counter_ns()

        try:
            result = _post_json(
                base_url=self.base_url,
                endpoint="/api/embed",
                timeout=self.timeout,
                payload={
                    "model": self.model,
                    "input": texts,
                },
            )

            embeddings = result.get("embeddings")

            if not isinstance(embeddings, list) or len(embeddings) != len(texts):
                raise RuntimeError("Ollama returned an invalid embedding collection.")

            vectors: list[list[float]] = []

            for vector in embeddings:
                if not isinstance(vector, list) or not vector:
                    raise RuntimeError("Ollama returned an empty embedding vector.")

                if not all(
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(value)
                    for value in vector
                ):
                    raise RuntimeError("Embedding contains invalid numeric values.")

                vectors.append([float(value) for value in vector])

            dimensions = {len(vector) for vector in vectors}

            if len(dimensions) != 1:
                raise RuntimeError("Embedding dimensions are inconsistent.")

        except Exception as error:
            self.performance.record(
                "embedding",
                started_at,
                success=False,
                error=error,
            )
            raise

        self.performance.record(
            "embedding",
            started_at,
            success=True,
        )

        return vectors

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        return self._embed_many(texts)

    def embed_query(
        self,
        text: str,
    ) -> list[float]:
        return self._embed_many([text])[0]

    async def aembed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        return await asyncio.to_thread(
            self.embed_documents,
            texts,
        )

    async def aembed_query(
        self,
        text: str,
    ) -> list[float]:
        return await asyncio.to_thread(
            self.embed_query,
            text,
        )


def _required_text(
    case: dict[str, Any],
    field: str,
    case_id: str,
) -> str:
    value = case.get(field)

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Case '{case_id}' has an invalid or empty '{field}'.")

    return value.strip()


def _to_ragas_sample(
    case: dict[str, Any],
) -> SingleTurnSample:
    case_id = str(case.get("case_id", "unknown"))

    question = _required_text(
        case,
        "question",
        case_id,
    )

    reference_answer = _required_text(
        case,
        "reference_answer",
        case_id,
    )

    generated_answer = _required_text(
        case,
        "generated_answer",
        case_id,
    )

    raw_contexts = case.get("retrieved_contexts", [])

    if not isinstance(raw_contexts, list):
        raise ValueError(f"Case '{case_id}' has invalid retrieved_contexts.")

    contexts: list[str] = []

    for index, context in enumerate(raw_contexts):
        if isinstance(context, dict):
            context_text = context.get("text")
        else:
            context_text = context

        if not isinstance(context_text, str) or not context_text.strip():
            raise ValueError(f"Case '{case_id}' has invalid context at index {index}.")

        contexts.append(context_text.strip())

    return SingleTurnSample(
        user_input=question,
        retrieved_contexts=contexts,
        response=generated_answer,
        reference=reference_answer,
    )


def _finite_float(value: Any) -> float | None:
    if value is None:
        return None

    try:
        result = float(value)
    except (TypeError, ValueError):
        return None

    return result if math.isfinite(result) else None


def _build_summary(
    case_results: list[dict[str, Any]],
    metric_names: list[str],
) -> dict[str, float | None]:
    summary: dict[str, float | None] = {}

    for metric_name in metric_names:
        values = [case[metric_name] for case in case_results if case.get(metric_name) is not None]

        summary[metric_name] = mean(values) if values else None

    return summary


def _evaluate_case_citations(
    case: dict[str, Any],
) -> dict[str, Any]:
    """Compare expected, extracted, and retrieved citation document IDs."""

    case_id = str(case.get("case_id", "unknown"))

    expected_ids = case.get("expected_citation_document_ids")

    if expected_ids is None:
        expected_ids = case.get("expected_citations", [])

    actual_ids = case.get("actual_citation_document_ids", [])
    retrieved_ids = case.get("retrieved_document_ids", [])

    for field_name, values in (
        ("expected_citation_document_ids", expected_ids),
        ("actual_citation_document_ids", actual_ids),
        ("retrieved_document_ids", retrieved_ids),
    ):
        if not isinstance(values, list):
            raise ValueError(f"Case '{case_id}' has invalid '{field_name}'.")

        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError(f"Case '{case_id}' has invalid document IDs in '{field_name}'.")

    expected_set = set(expected_ids)
    actual_set = set(actual_ids)
    retrieved_set = set(retrieved_ids)

    matched_ids = expected_set & actual_set
    missing_ids = expected_set - actual_set
    unexpected_ids = actual_set - expected_set
    unretrieved_ids = actual_set - retrieved_set

    duplicate_ids = sorted(
        {document_id for document_id in actual_ids if actual_ids.count(document_id) > 1}
    )

    if not expected_set and not actual_set:
        precision = recall = f1 = 1.0
    else:
        precision = len(matched_ids) / len(actual_set) if actual_set else 0.0

        recall = len(matched_ids) / len(expected_set) if expected_set else 0.0

        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    exact_match = expected_set == actual_set
    citations_within_retrieved_context = not unretrieved_ids

    citation_correct = exact_match and citations_within_retrieved_context and not duplicate_ids

    return {
        "expected_citation_document_ids": expected_ids,
        "actual_citation_document_ids": actual_ids,
        "matched_citation_document_ids": sorted(matched_ids),
        "missing_citation_document_ids": sorted(missing_ids),
        "unexpected_citation_document_ids": sorted(unexpected_ids),
        "unretrieved_citation_document_ids": sorted(unretrieved_ids),
        "duplicate_citation_document_ids": duplicate_ids,
        "citation_precision": precision,
        "citation_recall": recall,
        "citation_f1": f1,
        "citation_exact_match": exact_match,
        "citations_within_retrieved_context": (citations_within_retrieved_context),
        "citation_correct": citation_correct,
    }


def _evaluate_case_behavior(
    case: dict[str, Any],
) -> dict[str, Any] | None:
    """Compare expected and actual answer/abstain behavior."""

    expected = case.get("expected_behavior")
    actual = case.get("actual_behavior")

    if expected is None and actual is None:
        return None

    allowed_behaviors = {"answer", "abstain"}

    if expected not in allowed_behaviors:
        raise ValueError(f"Invalid expected behavior in case '{case.get('case_id')}'.")

    if actual not in allowed_behaviors:
        raise ValueError(f"Invalid actual behavior in case '{case.get('case_id')}'.")

    return {
        "expected_behavior": expected,
        "actual_behavior": actual,
        "behavior_correct": expected == actual,
        "answered_when_abstention_expected": (expected == "abstain" and actual == "answer"),
    }


def evaluate_llm_answers(
    dataset_path: str | Path,
    retrieval_fixture_path: str | Path,
    answer_fixture_path: str | Path,
    *,
    base_url: str = DEFAULT_OLLAMA_URL,
    generation_model: str = DEFAULT_GENERATION_MODEL,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    timeout: int = 180,
    output_path: str | Path = "reports/llm_answer_evaluation_report.json",
) -> dict[str, Any]:
    """
    Evaluate assembled answer cases with local Ollama models and Ragas.

    Returns case-level metric results, aggregate quality scores,
    inference performance metrics, token usage, and failure statistics.
    """

    evaluation_started_at = perf_counter_ns()

    assembled = load_answer_evaluation_dataset(
        dataset_path=dataset_path,
        retrieval_fixture_path=retrieval_fixture_path,
        answer_fixture_path=answer_fixture_path,
    )

    cases = assembled.get("case_results")

    if not isinstance(cases, list) or not cases:
        raise ValueError("The answer evaluation dataset contains no case results.")

    samples = [_to_ragas_sample(case) for case in cases]

    llm = OllamaRagasLLM(
        model=generation_model,
        base_url=base_url,
        timeout=timeout,
    )

    embeddings = OllamaRagasEmbeddings(
        model=embedding_model,
        base_url=base_url,
        timeout=timeout,
    )

    metrics = [
        Faithfulness(llm=llm),
        AnswerRelevancy(
            llm=llm,
            embeddings=embeddings,
        ),
        LLMContextPrecisionWithReference(llm=llm),
        LLMContextRecall(llm=llm),
    ]

    metric_names = [
        "faithfulness",
        "answer_relevancy",
        "llm_context_precision_with_reference",
        "context_recall",
    ]

    evaluation_dataset = EvaluationDataset(
        samples=samples,
        name="phase5_answer_evaluation",
    )

    run_config = RunConfig(
        max_workers=1,
        timeout=timeout,
    )

    evaluation_result = evaluate(
        dataset=evaluation_dataset,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
        run_config=run_config,
        raise_exceptions=False,
        show_progress=False,
        batch_size=1,
    )

    scores = evaluation_result.scores

    if len(scores) != len(cases):
        raise RuntimeError(
            "Ragas returned a different number of scores than the number of input cases."
        )

    case_results: list[dict[str, Any]] = []

    for case, score in zip(cases, scores):
        citation_evaluation = _evaluate_case_citations(case)
        behavior_evaluation = _evaluate_case_behavior(case)

        result: dict[str, Any] = {
            "case_id": case.get("case_id"),
            "faithfulness": _finite_float(score.get("faithfulness")),
            "answer_relevancy": _finite_float(score.get("answer_relevancy")),
            "llm_context_precision_with_reference": _finite_float(
                score.get("llm_context_precision_with_reference")
            ),
            "context_recall": _finite_float(score.get("context_recall")),
            "expected_citations": citation_evaluation["expected_citation_document_ids"],
            "fixture_citation_document_ids": case.get(
                "fixture_citation_document_ids",
                [],
            ),
            "expected_citation_document_ids": citation_evaluation["expected_citation_document_ids"],
            "actual_citation_document_ids": citation_evaluation["actual_citation_document_ids"],
            "citation_evaluation": citation_evaluation,
            "behavior_evaluation": behavior_evaluation,
        }

        case_results.append(result)

    summary = _build_summary(
        case_results,
        metric_names,
    )

    citation_evaluations = [result["citation_evaluation"] for result in case_results]

    if citation_evaluations:
        summary["citation_precision"] = mean(
            item["citation_precision"] for item in citation_evaluations
        )

        summary["citation_recall"] = mean(item["citation_recall"] for item in citation_evaluations)

        summary["citation_f1"] = mean(item["citation_f1"] for item in citation_evaluations)

        summary["citation_correctness_rate"] = mean(
            float(item["citation_correct"]) for item in citation_evaluations
        )

    else:
        summary["citation_precision"] = None
        summary["citation_recall"] = None
        summary["citation_f1"] = None
        summary["citation_correctness_rate"] = None

    behavior_evaluations = [
        result["behavior_evaluation"]
        for result in case_results
        if result["behavior_evaluation"] is not None
    ]

    if behavior_evaluations:
        summary["behavior_accuracy"] = mean(
            float(item["behavior_correct"]) for item in behavior_evaluations
        )

        summary["unexpected_answer_rate"] = mean(
            float(item["answered_when_abstention_expected"]) for item in behavior_evaluations
        )

    else:
        summary["behavior_accuracy"] = None
        summary["unexpected_answer_rate"] = None

    source_limitations = assembled.get("limitations", {})
    limitations: list[str] = []

    if isinstance(source_limitations, dict):
        for category, entries in source_limitations.items():
            if isinstance(entries, list):
                limitations.extend(f"{category}: {entry}" for entry in entries)
            else:
                limitations.append(f"{category}: {entries}")

    elif isinstance(source_limitations, list):
        limitations.extend(str(item) for item in source_limitations)

    elif source_limitations:
        limitations.append(str(source_limitations))

    if assembled.get("data_origin") == "synthetic":
        limitations.append(
            "Evaluation inputs are synthetic fixtures. "
            "Scores do not establish production RAG quality."
        )

    limitations.append(
        "A missing metric score indicates that Ragas did not produce a finite score for that case."
    )

    limitations.append(
        "Citation correctness is evaluated separately using citation IDs "
        "extracted from generated answers. It is not one of the four Ragas "
        "metrics and does not independently establish semantic support."
    )

    limitations.append(
        "Monetary inference cost is not calculated because "
        "no local inference cost rate is configured."
    )

    metadata = {
        "dataset_id": assembled["dataset_id"],
        "dataset_version": assembled["dataset_version"],
        "data_origin": assembled["data_origin"],
        "retrieval_fixture": assembled["retrieval_fixture"],
        "answer_fixture": assembled["answer_fixture"],
    }

    performance_report = {
        "evaluation_duration_ms": (perf_counter_ns() - evaluation_started_at) / 1_000_000,
        "generation": llm.performance.snapshot(),
        "embedding": embeddings.performance.snapshot(),
        "monetary_cost": {
            "amount": None,
            "currency": None,
            "status": "not_measured",
            "reason": ("No monetary cost rate is configured for local inference."),
        },
    }

    report_path = Path(output_path).expanduser()

    if not report_path.is_absolute():
        report_path = Path.cwd() / report_path

    report = {
        "dataset_metadata": metadata,
        "models": {
            "generation": generation_model,
            "embedding": embedding_model,
        },
        "metric_names": metric_names,
        "custom_metric_names": [
            "citation_precision",
            "citation_recall",
            "citation_f1",
            "citation_correctness_rate",
            "behavior_accuracy",
            "unexpected_answer_rate",
        ],
        "case_results": case_results,
        "summary": summary,
        "performance": performance_report,
        "limitations": limitations,
        "report_path": str(report_path),
    }

    try:
        report_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        report_json = json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )

        report_path.write_text(
            report_json,
            encoding="utf-8",
        )

    except (OSError, TypeError, ValueError) as error:
        raise RuntimeError(f"Failed to save evaluation report: {report_path}") from error

    return report
