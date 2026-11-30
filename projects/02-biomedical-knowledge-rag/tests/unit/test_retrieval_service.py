"""Unit tests for the biomedical retrieval service."""

import asyncio
import json

import httpx
import pytest

from biomedical_rag.embeddings.ollama import EMBEDDING_DIMENSION
from biomedical_rag.retrieval.service import search_biomedical_chunks
from biomedical_rag.schemas.chunk import DocumentChunk
from biomedical_rag.schemas.embedded_chunk import EmbeddedChunk


def run_async(coroutine):
    """Run an asynchronous test operation."""

    return asyncio.run(coroutine)


def create_embedding(first: float, second: float) -> list[float]:
    """Create a 768-dimensional embedding for testing."""

    return [first, second] + [0.0] * (EMBEDDING_DIMENSION - 2)


def create_embedded_chunk(
    chunk_index: int,
    embedding: list[float],
) -> EmbeddedChunk:
    """Create an embedded biomedical chunk for testing."""

    chunk = DocumentChunk(
        chunk_id=f"pubmed:123:chunk:{chunk_index}",
        document_id="pubmed:123",
        chunk_index=chunk_index,
        content=f"Research content {chunk_index}.",
        title="Example study",
        source="PubMed",
        source_id="123",
    )

    return EmbeddedChunk(
        chunk=chunk,
        embedding=embedding,
        model_name="nomic-embed-text:v1.5",
    )


def create_client(
    response_data: dict,
    requests: list,
) -> httpx.AsyncClient:
    """Create an HTTP client with a mocked Ollama response."""

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=response_data)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_search_returns_ranked_chunks() -> None:
    requests = []

    async def scenario():
        async with create_client(
            {"embedding": create_embedding(1.0, 0.0)},
            requests,
        ) as client:
            chunks = [
                create_embedded_chunk(0, create_embedding(0.0, 1.0)),
                create_embedded_chunk(1, create_embedding(1.0, 0.0)),
                create_embedded_chunk(2, create_embedding(0.8, 0.6)),
            ]

            return await search_biomedical_chunks(
                query="  What is diabetes?  ",
                embedded_chunks=chunks,
                client=client,
            )

    results = run_async(scenario())

    assert [item.chunk.chunk_index for item, _ in results] == [1, 2, 0]
    assert requests[0]["prompt"] == "search_query: What is diabetes?"


def test_search_respects_top_k() -> None:
    requests = []

    async def scenario():
        async with create_client(
            {"embedding": create_embedding(1.0, 0.0)},
            requests,
        ) as client:
            chunks = [
                create_embedded_chunk(0, create_embedding(0.0, 1.0)),
                create_embedded_chunk(1, create_embedding(1.0, 0.0)),
                create_embedded_chunk(2, create_embedding(0.8, 0.6)),
            ]

            return await search_biomedical_chunks(
                query="Diabetes",
                embedded_chunks=chunks,
                client=client,
                top_k=2,
            )

    results = run_async(scenario())

    assert len(results) == 2
    assert [item.chunk.chunk_index for item, _ in results] == [1, 2]


def test_search_returns_empty_list_without_embedding_empty_collection() -> None:
    requests = []

    async def scenario():
        async with create_client(
            {"embedding": create_embedding(1.0, 0.0)},
            requests,
        ) as client:
            return await search_biomedical_chunks(
                query="Diabetes",
                embedded_chunks=[],
                client=client,
            )

    results = run_async(scenario())

    assert results == []
    assert requests == []


@pytest.mark.parametrize("query", ["", "   "])
def test_search_rejects_empty_query(query: str) -> None:
    requests = []

    async def scenario():
        async with create_client(
            {"embedding": create_embedding(1.0, 0.0)},
            requests,
        ) as client:
            return await search_biomedical_chunks(
                query=query,
                embedded_chunks=[],
                client=client,
            )

    with pytest.raises(ValueError, match="Query must not be empty"):
        run_async(scenario())

    assert requests == []


def test_search_rejects_invalid_top_k() -> None:
    requests = []

    async def scenario():
        async with create_client(
            {"embedding": create_embedding(1.0, 0.0)},
            requests,
        ) as client:
            return await search_biomedical_chunks(
                query="Diabetes",
                embedded_chunks=[],
                client=client,
                top_k=0,
            )

    with pytest.raises(ValueError, match="top_k must be greater than zero"):
        run_async(scenario())

    assert requests == []


def test_search_propagates_embedding_errors() -> None:
    requests = []

    async def scenario():
        async with create_client({"embedding": [1.0]}, requests) as client:
            chunks = [
                create_embedded_chunk(0, create_embedding(1.0, 0.0)),
            ]

            return await search_biomedical_chunks(
                query="Diabetes",
                embedded_chunks=chunks,
                client=client,
            )

    with pytest.raises(ValueError, match="dimensions"):
        run_async(scenario())
