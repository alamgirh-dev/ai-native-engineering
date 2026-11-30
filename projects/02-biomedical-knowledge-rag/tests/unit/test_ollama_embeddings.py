"""Unit tests for the Ollama embedding adapter."""

import asyncio
import json

import httpx
import pytest

from biomedical_rag.embeddings.ollama import (
    EMBEDDING_DIMENSION,
    embed_document,
    embed_query,
)


def run_async(coroutine):
    """Run an asynchronous test operation."""

    return asyncio.run(coroutine)


def create_client(response_data: dict, requests: list) -> httpx.AsyncClient:
    """Create an HTTP client with a mocked Ollama response."""

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))

        return httpx.Response(200, json=response_data)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_embed_document_uses_document_prefix() -> None:
    requests = []

    async def scenario():
        async with create_client(
            {"embedding": [0.1] * EMBEDDING_DIMENSION},
            requests,
        ) as client:
            return await embed_document("Diabetes research", client)

    embedding = run_async(scenario())

    assert len(embedding) == EMBEDDING_DIMENSION
    assert requests[0]["prompt"] == "search_document: Diabetes research"


def test_embed_query_uses_query_prefix() -> None:
    requests = []

    async def scenario():
        async with create_client(
            {"embedding": [0.1] * EMBEDDING_DIMENSION},
            requests,
        ) as client:
            return await embed_query("What is diabetes?", client)

    embedding = run_async(scenario())

    assert len(embedding) == EMBEDDING_DIMENSION
    assert requests[0]["prompt"] == "search_query: What is diabetes?"


@pytest.mark.parametrize("embedding", [[], [0.1] * 10, [0.1] * 767])
def test_embedding_rejects_invalid_dimensions(embedding: list[float]) -> None:
    async def scenario():
        async with create_client({"embedding": embedding}, []) as client:
            return await embed_query("Diabetes", client)

    with pytest.raises(ValueError, match="dimensions"):
        run_async(scenario())


@pytest.mark.parametrize(
    "response_data",
    [
        {},
        {"embedding": "invalid"},
        {"embedding": None},
    ],
)
def test_embedding_rejects_invalid_response(response_data: dict) -> None:
    async def scenario():
        async with create_client(response_data, []) as client:
            return await embed_query("Diabetes", client)

    with pytest.raises(TypeError):
        run_async(scenario())


def test_embedding_rejects_non_finite_values() -> None:
    invalid_values = ",".join(["0.1"] * (EMBEDDING_DIMENSION - 1) + ["NaN"])
    response_content = f'{{"embedding":[{invalid_values}]}}'.encode()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=response_content)

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await embed_query("Diabetes", client)

    with pytest.raises(ValueError, match="invalid numeric values"):
        run_async(scenario())


def test_embedding_rejects_empty_text() -> None:
    async def scenario():
        async with create_client(
            {"embedding": [0.1] * EMBEDDING_DIMENSION},
            [],
        ) as client:
            return await embed_query("   ", client)

    with pytest.raises(ValueError, match="must not be empty"):
        run_async(scenario())
