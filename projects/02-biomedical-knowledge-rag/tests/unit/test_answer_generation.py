import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from biomedical_rag.citation_validation import CitationValidationError
from biomedical_rag.generation import (
    INSUFFICIENT_EVIDENCE_RESPONSE,
    generate_biomedical_answer,
)


def make_embedded_chunk(
    chunk_id: str,
    source_id: str,
    content: str,
) -> SimpleNamespace:
    chunk = SimpleNamespace(
        chunk_id=chunk_id,
        source_id=source_id,
        title=f"Study {source_id}",
        published_date="2025-01-01",
        url=f"https://pubmed.ncbi.nlm.nih.gov/{source_id}/",
        content=content,
    )
    return SimpleNamespace(chunk=chunk)


def run_generation(
    retrieved_chunks: list,
    handler,
    **kwargs,
) -> str:
    async def execute() -> str:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await generate_biomedical_answer(
                question="Does anticoagulation reduce stroke risk?",
                retrieved_chunks=retrieved_chunks,
                client=client,
                **kwargs,
            )

    return asyncio.run(execute())


def test_rejects_empty_question() -> None:
    async def execute() -> None:
        await generate_biomedical_answer(
            question="   ",
            retrieved_chunks=[],
            client=None,
        )

    with pytest.raises(ValueError, match="Question must not be empty"):
        asyncio.run(execute())


def test_rejects_empty_model_name() -> None:
    async def execute() -> None:
        await generate_biomedical_answer(
            question="What does the evidence show?",
            retrieved_chunks=[],
            client=None,
            model=" ",
        )

    with pytest.raises(ValueError, match="Model name must not be empty"):
        asyncio.run(execute())


@pytest.mark.parametrize(
    ("argument", "value", "message"),
    [
        ("max_context_chunks", 0, "max_context_chunks"),
        ("max_chunks_per_document", 0, "max_chunks_per_document"),
        ("max_chars_per_chunk", 0, "max_chars_per_chunk"),
    ],
)
def test_rejects_invalid_limits(
    argument: str,
    value: int,
    message: str,
) -> None:
    async def execute() -> None:
        await generate_biomedical_answer(
            question="What does the evidence show?",
            retrieved_chunks=[],
            client=None,
            **{argument: value},
        )

    with pytest.raises(ValueError, match=message):
        asyncio.run(execute())


def test_returns_abstention_when_no_evidence_is_retrieved() -> None:
    def unexpected_request(request: httpx.Request) -> httpx.Response:
        pytest.fail("Ollama should not be called without retrieved evidence")

    result = run_generation([], unexpected_request)

    assert result == INSUFFICIENT_EVIDENCE_RESPONSE


def test_deduplicates_chunks_and_limits_chunks_per_document() -> None:
    chunks = [
        (make_embedded_chunk("chunk-1", "1001", "First evidence."), 0.9),
        (make_embedded_chunk("chunk-1", "1001", "Duplicate evidence."), 0.8),
        (make_embedded_chunk("chunk-2", "1001", "Second evidence."), 0.7),
        (make_embedded_chunk("chunk-3", "1001", "Third evidence."), 0.6),
        (make_embedded_chunk("chunk-4", "1002", "Other study evidence."), 0.5),
    ]
    captured_prompts: list[str] = []

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        payload = request.read().decode()
        captured_prompts.append(payload)
        return httpx.Response(
            200,
            json={"response": "Evidence-grounded answer. [PMID: 1001] [PMID: 1002]"},
        )

    result = run_generation(
        chunks,
        ollama_handler,
        max_context_chunks=5,
        max_chunks_per_document=2,
    )

    assert result == "Evidence-grounded answer. [PMID: 1001] [PMID: 1002]"
    assert len(captured_prompts) == 1

    prompt = captured_prompts[0]

    assert "First evidence." in prompt
    assert "Second evidence." in prompt
    assert "Other study evidence." in prompt
    assert "Duplicate evidence." not in prompt
    assert "Third evidence." not in prompt


def test_sends_expected_model_and_generation_options() -> None:
    captured_payloads: list[dict] = []

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(request.read()))
        return httpx.Response(
            200,
            json={"response": "Generated answer. [PMID: 1001]"},
        )

    result = run_generation(
        [(make_embedded_chunk("chunk-1", "1001", "Clinical evidence."), 0.9)],
        ollama_handler,
    )

    assert result == "Generated answer. [PMID: 1001]"
    assert captured_payloads[0]["model"] == "qwen2.5:3b"
    assert captured_payloads[0]["stream"] is False
    assert captured_payloads[0]["options"]["temperature"] == 0
    assert "Clinical evidence." in captured_payloads[0]["prompt"]


def test_rejects_invalid_ollama_response_payload() -> None:
    def ollama_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content="[]",
            headers={"Content-Type": "application/json"},
        )

    with pytest.raises(TypeError, match="Invalid Ollama response payload"):
        run_generation(
            [(make_embedded_chunk("chunk-1", "1001", "Evidence."), 0.9)],
            ollama_handler,
        )


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"response": ""},
        {"response": "   "},
        {"response": None},
    ],
)
def test_rejects_empty_ollama_answer(payload: dict) -> None:
    def ollama_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    with pytest.raises(ValueError, match="Ollama returned an empty answer"):
        run_generation(
            [(make_embedded_chunk("chunk-1", "1001", "Evidence."), 0.9)],
            ollama_handler,
        )


def test_propagates_ollama_http_error() -> None:
    def ollama_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="Ollama server error")

    with pytest.raises(httpx.HTTPStatusError):
        run_generation(
            [(make_embedded_chunk("chunk-1", "1001", "Evidence."), 0.9)],
            ollama_handler,
        )


def test_rejects_unsupported_pmid_from_ollama() -> None:
    def ollama_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"response": "Unsupported finding. [PMID: 99999999]"},
        )

    with pytest.raises(
        CitationValidationError,
        match="unsupported PMID citations: 99999999",
    ):
        run_generation(
            [
                (
                    make_embedded_chunk("chunk-1", "1001", "Clinical evidence."),
                    0.9,
                )
            ],
            ollama_handler,
        )


def test_rejects_ollama_answer_without_citation() -> None:
    def ollama_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"response": "Anticoagulation may reduce stroke risk."},
        )

    with pytest.raises(
        CitationValidationError,
        match="at least one PMID citation",
    ):
        run_generation(
            [
                (
                    make_embedded_chunk("chunk-1", "1001", "Clinical evidence."),
                    0.9,
                )
            ],
            ollama_handler,
        )


def test_prompt_distinguishes_direct_comparative_evidence_from_descriptive_evidence() -> None:
    captured_prompts: list[str] = []

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.read())
        captured_prompts.append(payload["prompt"])

        return httpx.Response(
            200,
            json={"response": "The evidence is insufficient. [PMID: 1001]"},
        )

    run_generation(
        [
            (
                make_embedded_chunk(
                    "chunk-1",
                    "1001",
                    (
                        "Anticoagulant group: 247 patients. "
                        "Non-anticoagulant group: 95 patients. "
                        "Observed stroke incidence: 2.9% versus 7.1%."
                    ),
                ),
                0.9,
            )
        ],
        ollama_handler,
    )

    prompt = captured_prompts[0]

    assert "A direct comparison exists when" in prompt
    assert "comparator group" in prompt
    assert "Do not claim that no direct comparison exists" in prompt

    assert "descriptive prescribing rates" in prompt.lower()


def test_retries_with_explicit_sentence_final_citation_format() -> None:
    captured_prompts: list[str] = []
    responses = [
        "The study reports an association [PMID: 1001].",
        "The study reports an association. [PMID: 1001]",
    ]

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        captured_prompts.append(request.read().decode("utf-8"))
        response = responses[len(captured_prompts) - 1]

        return httpx.Response(
            200,
            json={"response": response},
        )

    result = run_generation(
        [
            (
                make_embedded_chunk("chunk-1", "1001", "Clinical evidence."),
                0.9,
            )
        ],
        ollama_handler,
    )

    assert result == "The study reports an association. [PMID: 1001]"
    assert len(captured_prompts) == 2
    assert "Place sentence-ending punctuation before each citation." in captured_prompts[1]
    assert "The study reports an association. [PMID: 12345678]" in captured_prompts[1]


def test_normalizes_trailing_punctuation_before_pmid_citation_when_enabled() -> None:
    def ollama_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"response": "The study reports an association [PMID: 1001]."},
        )

    result = run_generation(
        [
            (
                make_embedded_chunk("chunk-1", "1001", "Clinical evidence."),
                0.9,
            )
        ],
        ollama_handler,
        normalize_citation_punctuation=True,
    )

    assert result == "The study reports an association. [PMID: 1001]"
