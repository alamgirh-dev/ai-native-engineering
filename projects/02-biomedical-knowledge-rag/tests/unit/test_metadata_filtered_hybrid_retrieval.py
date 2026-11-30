"""Unit tests for metadata-filtered hybrid retrieval."""

import asyncio
import json
from datetime import date

import httpx
import pytest

from biomedical_rag.embeddings.ollama import EMBEDDING_DIMENSION
from biomedical_rag.retrieval.bm25 import BM25Retriever
from biomedical_rag.retrieval.hybrid import search_hybrid_chunks
from biomedical_rag.schemas.chunk import DocumentChunk
from biomedical_rag.schemas.embedded_chunk import EmbeddedChunk


def create_embedded_chunk(
    chunk_index: int,
    source: str,
    published_date: date,
    publication_type: str,
) -> EmbeddedChunk:
    """Create an embedded biomedical chunk for hybrid retrieval tests."""

    chunk = DocumentChunk(
        chunk_id=f"pubmed:{chunk_index}:chunk:0",
        document_id=f"pubmed:{chunk_index}",
        chunk_index=0,
        content=f"Biomedical research content {chunk_index}.",
        title=f"Example study {chunk_index}",
        source=source,
        source_id=str(chunk_index),
        published_date=published_date,
        metadata={"publication_type": publication_type},
    )

    return EmbeddedChunk(
        chunk=chunk,
        embedding=[1.0, 0.0] + [0.0] * (EMBEDDING_DIMENSION - 2),
        model_name="nomic-embed-text:v1.5",
    )


@pytest.fixture
def embedded_chunks() -> list[EmbeddedChunk]:
    """Provide chunks with different metadata."""

    return [
        create_embedded_chunk(1, "PubMed", date(2022, 5, 10), "Clinical Trial"),
        create_embedded_chunk(2, "PubMed", date(2023, 8, 15), "Review"),
        create_embedded_chunk(3, "Europe PMC", date(2024, 2, 20), "Clinical Trial"),
    ]


@pytest.fixture
def bm25_retriever(embedded_chunks: list[EmbeddedChunk]) -> BM25Retriever:
    """Create a BM25 index containing all test chunks."""

    return BM25Retriever([item.chunk for item in embedded_chunks])


def create_client(requests: list) -> httpx.AsyncClient:
    """Create an HTTP client with a mocked Ollama embedding response."""

    embedding = [1.0, 0.0] + [0.0] * (EMBEDDING_DIMENSION - 2)

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"embedding": embedding})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_hybrid_search_filters_both_retrievers_by_source(
    embedded_chunks: list[EmbeddedChunk],
    bm25_retriever: BM25Retriever,
) -> None:
    requests = []

    async def scenario():
        async with create_client(requests) as client:
            return await search_hybrid_chunks(
                query="biomedical research",
                embedded_chunks=embedded_chunks,
                bm25_retriever=bm25_retriever,
                client=client,
                source="PubMed",
            )

    results = asyncio.run(scenario())

    assert {item.chunk.source_id for item, _ in results} == {"1", "2"}
    assert len(requests) == 1


def test_hybrid_search_filters_by_publication_date(
    embedded_chunks: list[EmbeddedChunk],
    bm25_retriever: BM25Retriever,
) -> None:
    requests = []

    async def scenario():
        async with create_client(requests) as client:
            return await search_hybrid_chunks(
                query="biomedical research",
                embedded_chunks=embedded_chunks,
                bm25_retriever=bm25_retriever,
                client=client,
                published_from=date(2023, 1, 1),
                published_to=date(2023, 12, 31),
            )

    results = asyncio.run(scenario())

    assert [item.chunk.source_id for item, _ in results] == ["2"]


def test_hybrid_search_filters_by_metadata(
    embedded_chunks: list[EmbeddedChunk],
    bm25_retriever: BM25Retriever,
) -> None:
    requests = []

    async def scenario():
        async with create_client(requests) as client:
            return await search_hybrid_chunks(
                query="biomedical research",
                embedded_chunks=embedded_chunks,
                bm25_retriever=bm25_retriever,
                client=client,
                metadata={"publication_type": "Clinical Trial"},
            )

    results = asyncio.run(scenario())

    assert {item.chunk.source_id for item, _ in results} == {"1", "3"}


def test_hybrid_search_skips_embedding_when_no_chunks_match(
    embedded_chunks: list[EmbeddedChunk],
    bm25_retriever: BM25Retriever,
) -> None:
    requests = []

    async def scenario():
        async with create_client(requests) as client:
            return await search_hybrid_chunks(
                query="biomedical research",
                embedded_chunks=embedded_chunks,
                bm25_retriever=bm25_retriever,
                client=client,
                source="Nonexistent Source",
            )

    results = asyncio.run(scenario())

    assert results == []
    assert requests == []


def test_hybrid_search_rejects_invalid_date_range(
    embedded_chunks: list[EmbeddedChunk],
    bm25_retriever: BM25Retriever,
) -> None:
    requests = []

    async def scenario():
        async with create_client(requests) as client:
            return await search_hybrid_chunks(
                query="biomedical research",
                embedded_chunks=embedded_chunks,
                bm25_retriever=bm25_retriever,
                client=client,
                published_from=date(2024, 1, 1),
                published_to=date(2023, 1, 1),
            )

    with pytest.raises(ValueError, match="published_from"):
        asyncio.run(scenario())

    assert requests == []
