from __future__ import annotations

from time import perf_counter_ns
from typing import Any

import pytest

from ai_evaluation_reliability_observability import (
    llm_answer_evaluation as evaluation,
)


def test_performance_recorder_aggregates_generation_tokens() -> None:
    recorder = evaluation._PerformanceRecorder()

    recorder.record(
        "generation",
        perf_counter_ns() - 1_000_000,
        success=True,
        response={
            "prompt_eval_count": 100,
            "eval_count": 25,
        },
    )

    result = recorder.snapshot()
    summary = result["summary"]

    assert summary["request_count"] == 1
    assert summary["successful_requests"] == 1
    assert summary["failed_requests"] == 0
    assert summary["prompt_tokens"] == 100
    assert summary["completion_tokens"] == 25
    assert summary["total_tokens"] == 125
    assert summary["mean_latency_ms"] >= 0


def test_performance_recorder_tracks_failed_requests() -> None:
    recorder = evaluation._PerformanceRecorder()

    recorder.record(
        "generation",
        perf_counter_ns() - 1_000_000,
        success=False,
        error=RuntimeError("synthetic failure"),
    )

    result = recorder.snapshot()
    summary = result["summary"]

    assert summary["request_count"] == 1
    assert summary["successful_requests"] == 0
    assert summary["failed_requests"] == 1
    assert summary["prompt_tokens"] is None
    assert summary["completion_tokens"] is None
    assert result["requests"][0]["error_type"] == "RuntimeError"


def test_performance_recorder_returns_none_for_missing_tokens() -> None:
    recorder = evaluation._PerformanceRecorder()

    recorder.record(
        "generation",
        perf_counter_ns() - 1_000_000,
        success=True,
        response={"response": "synthetic answer"},
    )

    summary = recorder.snapshot()["summary"]

    assert summary["successful_requests"] == 1
    assert summary["prompt_tokens"] is None
    assert summary["completion_tokens"] is None
    assert summary["total_tokens"] is None


def test_performance_recorder_aggregates_multiple_requests() -> None:
    recorder = evaluation._PerformanceRecorder()

    for prompt_tokens, completion_tokens in ((100, 20), (200, 30)):
        recorder.record(
            "generation",
            perf_counter_ns() - 1_000_000,
            success=True,
            response={
                "prompt_eval_count": prompt_tokens,
                "eval_count": completion_tokens,
            },
        )

    summary = recorder.snapshot()["summary"]

    assert summary["request_count"] == 2
    assert summary["successful_requests"] == 2
    assert summary["prompt_tokens"] == 300
    assert summary["completion_tokens"] == 50
    assert summary["total_tokens"] == 350
    assert summary["max_latency_ms"] >= 0


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, 0),
        (10, 10),
        (-1, None),
        (True, None),
        (False, None),
        (1.5, None),
        ("10", None),
        (None, None),
    ],
)
def test_non_negative_int_validates_token_counts(
    value: Any,
    expected: int | None,
) -> None:
    assert evaluation._non_negative_int(value) == expected


def test_ollama_generation_records_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_post_json(**kwargs: Any) -> dict[str, Any]:
        return {
            "response": "Synthetic response",
            "done": True,
            "prompt_eval_count": 40,
            "eval_count": 12,
        }

    monkeypatch.setattr(evaluation, "_post_json", fake_post_json)

    llm = evaluation.OllamaRagasLLM()

    result = llm._generate_once(
        prompt="Test prompt",
        temperature=0.01,
        stop=None,
    )

    summary = llm.performance.snapshot()["summary"]

    assert result["response"] == "Synthetic response"
    assert summary["successful_requests"] == 1
    assert summary["failed_requests"] == 0
    assert summary["prompt_tokens"] == 40
    assert summary["completion_tokens"] == 12


def test_ollama_generation_records_empty_response_as_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        evaluation,
        "_post_json",
        lambda **kwargs: {"response": ""},
    )

    llm = evaluation.OllamaRagasLLM()

    with pytest.raises(RuntimeError, match="empty response"):
        llm._generate_once(
            prompt="Test prompt",
            temperature=0.01,
            stop=None,
        )

    summary = llm.performance.snapshot()["summary"]

    assert summary["failed_requests"] == 1
    assert summary["successful_requests"] == 0


def test_ollama_generation_records_api_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_request(**kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("synthetic API failure")

    monkeypatch.setattr(evaluation, "_post_json", fail_request)

    llm = evaluation.OllamaRagasLLM()

    with pytest.raises(RuntimeError, match="synthetic API failure"):
        llm._generate_once(
            prompt="Test prompt",
            temperature=0.01,
            stop=None,
        )

    result = llm.performance.snapshot()

    assert result["summary"]["failed_requests"] == 1
    assert result["requests"][0]["error_type"] == "RuntimeError"


def test_ollama_embeddings_record_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_post_json(**kwargs: Any) -> dict[str, Any]:
        return {
            "embeddings": [
                [0.1, 0.2],
                [0.3, 0.4],
            ]
        }

    monkeypatch.setattr(evaluation, "_post_json", fake_post_json)

    embeddings = evaluation.OllamaRagasEmbeddings()

    result = embeddings.embed_documents(["text one", "text two"])
    summary = embeddings.performance.snapshot()["summary"]

    assert result == [[0.1, 0.2], [0.3, 0.4]]
    assert summary["request_count"] == 1
    assert summary["successful_requests"] == 1
    assert summary["failed_requests"] == 0
    assert summary["total_latency_ms"] >= 0
    assert summary["total_tokens"] is None


def test_ollama_embeddings_record_invalid_response_as_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        evaluation,
        "_post_json",
        lambda **kwargs: {"embeddings": []},
    )

    embeddings = evaluation.OllamaRagasEmbeddings()

    with pytest.raises(RuntimeError, match="invalid embedding collection"):
        embeddings.embed_documents(["synthetic text"])

    summary = embeddings.performance.snapshot()["summary"]

    assert summary["failed_requests"] == 1
    assert summary["successful_requests"] == 0


def test_empty_embedding_input_does_not_create_request() -> None:
    embeddings = evaluation.OllamaRagasEmbeddings()

    assert embeddings.embed_documents([]) == []
    assert embeddings.performance.snapshot()["summary"]["request_count"] == 0
