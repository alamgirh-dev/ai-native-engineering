"""Unit tests for Ollama-based biomedical reranking."""

import asyncio
import json

import httpx
import pytest

from biomedical_rag.embeddings.ollama import EMBEDDING_DIMENSION
from biomedical_rag.retrieval.reranking import (
    LlamaCppReranker,
    OllamaReranker,
)
from biomedical_rag.schemas.chunk import DocumentChunk
from biomedical_rag.schemas.embedded_chunk import EmbeddedChunk


def run_async(coroutine):
    """Run an asynchronous test operation."""

    return asyncio.run(coroutine)


def create_embedded_chunk(chunk_index: int, content: str) -> EmbeddedChunk:
    """Create an embedded biomedical chunk for testing."""

    chunk = DocumentChunk(
        chunk_id=f"pubmed:123:chunk:{chunk_index}",
        document_id="pubmed:123",
        chunk_index=chunk_index,
        content=content,
        title="Example study",
        source="PubMed",
        source_id="123",
    )

    return EmbeddedChunk(
        chunk=chunk,
        embedding=[0.1] * EMBEDDING_DIMENSION,
        model_name="nomic-embed-text:v1.5",
    )


def create_client(
    response_data: dict | str,
    requests: list,
) -> httpx.AsyncClient:
    """Create an HTTP client with a mocked reranker response."""

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))

        if isinstance(response_data, str):
            return httpx.Response(
                200,
                content=response_data,
                headers={"Content-Type": "application/json"},
            )

        return httpx.Response(200, json=response_data)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_ollama_reranker_sorts_candidates_by_relevance_score() -> None:
    requests = []
    candidates = [
        create_embedded_chunk(0, "Diabetes and glucose monitoring."),
        create_embedded_chunk(1, "Hypertension and blood pressure."),
        create_embedded_chunk(2, "Diabetes treatment outcomes."),
    ]

    response_data = {
        "response": json.dumps(
            {
                "rankings": [
                    {
                        "chunk_id": "pubmed:123:chunk:2",
                        "relevance_score": 0.95,
                    },
                    {
                        "chunk_id": "pubmed:123:chunk:0",
                        "relevance_score": 0.80,
                    },
                    {
                        "chunk_id": "pubmed:123:chunk:1",
                        "relevance_score": 0.10,
                    },
                ]
            }
        )
    }

    async def scenario():
        async with create_client(response_data, requests) as client:
            reranker = OllamaReranker(client=client)
            return await reranker(
                query="Diabetes treatment effectiveness",
                candidates=candidates,
            )

    results = run_async(scenario())

    assert [item.chunk.chunk_index for item, _ in results] == [2, 0, 1]
    assert [score for _, score in results] == [0.95, 0.80, 0.10]

    assert len(requests) == 1
    assert requests[0]["model"] == "qwen3.5:4b-q4_K_M"
    assert requests[0]["stream"] is False
    assert "Diabetes treatment effectiveness" in requests[0]["prompt"]
    expected_score_values = [round(index / 100, 2) for index in range(101)]
    assert requests[0]["format"] == {
        "type": "object",
        "properties": {
            "rankings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "chunk_id": {
                            "type": "string",
                            "enum": [
                                "pubmed:123:chunk:0",
                                "pubmed:123:chunk:1",
                                "pubmed:123:chunk:2",
                            ],
                        },
                        "relevance_score": {
                            "type": "number",
                            "enum": expected_score_values,
                        },
                    },
                    "required": ["chunk_id", "relevance_score"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["rankings"],
        "additionalProperties": False,
    }


def test_ollama_reranker_rejects_empty_query() -> None:
    requests = []
    candidates = [create_embedded_chunk(0, "Diabetes research.")]

    async def scenario():
        async with create_client({"response": "{}"}, requests) as client:
            reranker = OllamaReranker(client=client)
            return await reranker("   ", candidates)

    with pytest.raises(ValueError, match="Query must not be empty"):
        run_async(scenario())

    assert requests == []


def test_ollama_reranker_returns_empty_list_without_candidates() -> None:
    requests = []

    async def scenario():
        async with create_client({"response": "{}"}, requests) as client:
            reranker = OllamaReranker(client=client)
            return await reranker("Diabetes treatment", [])

    results = run_async(scenario())

    assert results == []
    assert requests == []


@pytest.mark.parametrize(
    ("response_text", "exception", "message"),
    [
        ("invalid json", ValueError, "invalid ranking JSON"),
        (
            json.dumps(
                {
                    "rankings": [
                        {
                            "chunk_id": "unknown:chunk",
                            "relevance_score": 0.9,
                        }
                    ]
                }
            ),
            ValueError,
            "unknown chunk ID",
        ),
        (
            json.dumps(
                {
                    "rankings": [
                        {
                            "chunk_id": "pubmed:123:chunk:0",
                            "relevance_score": 0.9,
                        },
                        {
                            "chunk_id": "pubmed:123:chunk:0",
                            "relevance_score": 0.8,
                        },
                    ]
                }
            ),
            ValueError,
            "duplicate chunk ID",
        ),
        (
            json.dumps(
                {
                    "rankings": [
                        {
                            "chunk_id": "pubmed:123:chunk:0",
                            "relevance_score": 1.5,
                        },
                        {
                            "chunk_id": "pubmed:123:chunk:1",
                            "relevance_score": 0.5,
                        },
                    ]
                }
            ),
            ValueError,
            "between 0.0 and 1.0",
        ),
        (
            json.dumps(
                {
                    "rankings": [
                        {
                            "chunk_id": "pubmed:123:chunk:0",
                            "relevance_score": 0.9,
                        }
                    ]
                }
            ),
            ValueError,
            "every candidate",
        ),
    ],
)
def test_ollama_reranker_rejects_invalid_model_output(
    response_text: str,
    exception: type[Exception],
    message: str,
) -> None:
    requests = []
    candidates = [
        create_embedded_chunk(0, "Diabetes research."),
        create_embedded_chunk(1, "Hypertension research."),
    ]

    async def scenario():
        async with create_client({"response": response_text}, requests) as client:
            reranker = OllamaReranker(client=client)
            return await reranker("Diabetes treatment", candidates)

    with pytest.raises(exception, match=message):
        run_async(scenario())

    assert len(requests) == 1


def test_llama_cpp_reranker_sorts_results_and_maps_document_indices() -> None:
    requests = []
    candidates = [
        create_embedded_chunk(0, "Diabetes and glucose monitoring."),
        create_embedded_chunk(1, "Hypertension and blood pressure."),
        create_embedded_chunk(2, "Diabetes treatment outcomes."),
    ]

    response_data = {
        "results": [
            {"index": 2, "relevance_score": 0.95},
            {"index": 0, "relevance_score": 0.80},
            {"index": 1, "relevance_score": 0.10},
        ]
    }

    async def scenario():
        async with create_client(response_data, requests) as client:
            reranker = LlamaCppReranker(client=client)
            return await reranker(
                query="Diabetes treatment effectiveness",
                candidates=candidates,
            )

    results = run_async(scenario())

    assert [item.chunk.chunk_index for item, _ in results] == [2, 0, 1]
    assert [score for _, score in results] == [0.95, 0.80, 0.10]

    assert len(requests) == 1
    assert requests[0] == {
        "query": "Diabetes treatment effectiveness",
        "documents": [
            "Title: Example study\n\nContent: Diabetes and glucose monitoring.",
            "Title: Example study\n\nContent: Hypertension and blood pressure.",
            "Title: Example study\n\nContent: Diabetes treatment outcomes.",
        ],
        "top_n": 3,
    }


def test_llama_cpp_reranker_rejects_empty_query() -> None:
    requests = []
    candidates = [create_embedded_chunk(0, "Diabetes research.")]

    async def scenario():
        async with create_client({"results": []}, requests) as client:
            reranker = LlamaCppReranker(client=client)
            return await reranker("   ", candidates)

    with pytest.raises(ValueError, match="Query must not be empty"):
        run_async(scenario())

    assert requests == []


def test_llama_cpp_reranker_returns_empty_list_without_candidates() -> None:
    requests = []

    async def scenario():
        async with create_client({"results": []}, requests) as client:
            reranker = LlamaCppReranker(client=client)
            return await reranker("Diabetes treatment", [])

    results = run_async(scenario())

    assert results == []
    assert requests == []


@pytest.mark.parametrize(
    ("response_data", "exception", "message"),
    [
        (
            {"other": []},
            TypeError,
            "results list",
        ),
        (
            {"results": [{"index": "0", "relevance_score": 0.9}]},
            TypeError,
            "Invalid reranker document index",
        ),
        (
            {"results": [{"index": 2, "relevance_score": 0.9}]},
            ValueError,
            "Unknown reranker document index",
        ),
        (
            {
                "results": [
                    {"index": 0, "relevance_score": 0.9},
                    {"index": 0, "relevance_score": 0.8},
                ]
            },
            ValueError,
            "duplicate document index",
        ),
        (
            {"results": [{"index": 0, "relevance_score": 0.9}]},
            ValueError,
            "every candidate",
        ),
        (
            {
                "results": [
                    {"index": 0, "relevance_score": 1.5},
                    {"index": 1, "relevance_score": 0.5},
                ]
            },
            ValueError,
            "Invalid relevance score",
        ),
        (
            {
                "results": [
                    {"index": 0, "relevance_score": True},
                    {"index": 1, "relevance_score": 0.5},
                ]
            },
            ValueError,
            "Invalid relevance score",
        ),
        (
            ('{"results":[{"index":0,"relevance_score":NaN},{"index":1,"relevance_score":0.5}]}'),
            ValueError,
            "Invalid relevance score",
        ),
    ],
)
def test_llama_cpp_reranker_rejects_invalid_server_output(
    response_data: dict | str,
    exception: type[Exception],
    message: str,
) -> None:
    requests = []
    candidates = [
        create_embedded_chunk(0, "Diabetes research."),
        create_embedded_chunk(1, "Hypertension research."),
    ]

    async def scenario():
        async with create_client(response_data, requests) as client:
            reranker = LlamaCppReranker(client=client)
            return await reranker("Diabetes treatment", candidates)

    with pytest.raises(exception, match=message):
        run_async(scenario())

    assert len(requests) == 1
