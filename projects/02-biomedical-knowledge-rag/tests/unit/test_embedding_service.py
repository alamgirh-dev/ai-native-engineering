"""Unit tests for the biomedical chunk embedding service."""

import asyncio
import json

import httpx
import pytest

from biomedical_rag.embeddings.ollama import EMBEDDING_DIMENSION, EMBEDDING_MODEL
from biomedical_rag.embeddings.service import embed_chunks
from biomedical_rag.schemas.chunk import DocumentChunk


def run_async(coroutine):
    """Run an asynchronous test operation."""

    return asyncio.run(coroutine)


def create_chunk(chunk_index: int, content: str) -> DocumentChunk:
    """Create a biomedical document chunk for testing."""

    return DocumentChunk(
        chunk_id=f"pubmed:123:chunk:{chunk_index}",
        document_id="pubmed:123",
        chunk_index=chunk_index,
        content=content,
        title="Example study",
        source="PubMed",
        source_id="123",
    )


def test_embed_chunks_returns_embedded_chunks() -> None:
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))

        return httpx.Response(
            200,
            json={"embedding": [0.1] * EMBEDDING_DIMENSION},
        )

    async def scenario():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
        ) as client:
            chunks = [
                create_chunk(0, "Diabetes research."),
                create_chunk(1, "Cardiovascular research."),
            ]

            return await embed_chunks(chunks, client)

    embedded_chunks = run_async(scenario())

    assert len(embedded_chunks) == 2
    assert embedded_chunks[0].chunk.chunk_id == "pubmed:123:chunk:0"
    assert embedded_chunks[1].chunk.chunk_id == "pubmed:123:chunk:1"
    assert all(len(item.embedding) == EMBEDDING_DIMENSION for item in embedded_chunks)
    assert all(item.model_name == EMBEDDING_MODEL for item in embedded_chunks)
    assert requests[0]["prompt"] == "search_document: Diabetes research."
    assert requests[1]["prompt"] == "search_document: Cardiovascular research."


def test_embed_chunks_returns_empty_list_for_empty_input() -> None:
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"embedding": [0.1] * EMBEDDING_DIMENSION})

    async def scenario():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
        ) as client:
            return await embed_chunks([], client)

    embedded_chunks = run_async(scenario())

    assert embedded_chunks == []
    assert requests == []


def test_embed_chunks_propagates_embedding_errors() -> None:
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1

        dimensions = EMBEDDING_DIMENSION if call_count == 1 else 10

        return httpx.Response(
            200,
            json={"embedding": [0.1] * dimensions},
        )

    async def scenario():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
        ) as client:
            chunks = [
                create_chunk(0, "Valid research."),
                create_chunk(1, "Invalid embedding response."),
            ]

            return await embed_chunks(chunks, client)

    with pytest.raises(ValueError, match="dimensions"):
        run_async(scenario())
