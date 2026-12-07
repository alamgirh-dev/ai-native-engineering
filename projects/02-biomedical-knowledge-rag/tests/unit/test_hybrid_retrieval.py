"""Unit tests for hybrid biomedical retrieval."""

import asyncio
import json

import httpx
import pytest

from biomedical_rag.embeddings.ollama import EMBEDDING_DIMENSION
from biomedical_rag.retrieval.bm25 import BM25Retriever
from biomedical_rag.retrieval.hybrid import search_hybrid_chunks
from biomedical_rag.retrieval.reranking import OllamaReranker
from biomedical_rag.schemas.chunk import DocumentChunk
from biomedical_rag.schemas.embedded_chunk import EmbeddedChunk


def run_async(coroutine):
    """Run an asynchronous test operation."""

    return asyncio.run(coroutine)


def create_embedding(first: float, second: float) -> list[float]:
    """Create a 768-dimensional embedding for testing."""

    return [first, second] + [0.0] * (EMBEDDING_DIMENSION - 2)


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


def create_embedded_chunk(
    chunk_index: int,
    content: str,
    embedding: list[float],
) -> EmbeddedChunk:
    """Create an embedded biomedical chunk for testing."""

    return EmbeddedChunk(
        chunk=create_chunk(chunk_index, content),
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


def create_retrieval_data():
    """Create shared vector and lexical retrieval test data."""

    embedded_chunks = [
        create_embedded_chunk(
            0,
            "Diabetes glucose monitoring and blood sugar control.",
            create_embedding(0.8, 0.6),
        ),
        create_embedded_chunk(
            1,
            "Hypertension blood pressure cardiovascular research.",
            create_embedding(1.0, 0.0),
        ),
        create_embedded_chunk(
            2,
            "Diabetes treatment and glucose management.",
            create_embedding(0.6, 0.8),
        ),
    ]

    bm25_retriever = BM25Retriever([embedded_chunk.chunk for embedded_chunk in embedded_chunks])

    return embedded_chunks, bm25_retriever


def test_hybrid_search_combines_vector_and_lexical_results() -> None:
    requests = []

    async def scenario():
        embedded_chunks, bm25_retriever = create_retrieval_data()

        async with create_client(
            {"embedding": create_embedding(1.0, 0.0)},
            requests,
        ) as client:
            return await search_hybrid_chunks(
                query="Diabetes",
                embedded_chunks=embedded_chunks,
                bm25_retriever=bm25_retriever,
                client=client,
            )

    results = run_async(scenario())

    assert len(results) == 3
    assert {chunk.chunk.chunk_index for chunk, _ in results} == {0, 1, 2}
    assert all(score > 0 for _, score in results)
    assert requests[0]["prompt"] == "search_query: Diabetes"


def test_hybrid_search_respects_top_k() -> None:
    requests = []

    async def scenario():
        embedded_chunks, bm25_retriever = create_retrieval_data()

        async with create_client(
            {"embedding": create_embedding(1.0, 0.0)},
            requests,
        ) as client:
            return await search_hybrid_chunks(
                query="Diabetes",
                embedded_chunks=embedded_chunks,
                bm25_retriever=bm25_retriever,
                client=client,
                top_k=2,
            )

    results = run_async(scenario())

    assert len(results) == 2


def test_hybrid_search_uses_reranker_to_reorder_candidates() -> None:
    requests = []
    reranker_calls = []

    async def reranker(query, candidates):
        reranker_calls.append((query, candidates))

        return [
            (candidate, float(score))
            for score, candidate in enumerate(reversed(candidates), start=1)
        ]

    async def scenario():
        embedded_chunks, bm25_retriever = create_retrieval_data()

        async with create_client(
            {"embedding": create_embedding(1.0, 0.0)},
            requests,
        ) as client:
            return await search_hybrid_chunks(
                query="Diabetes",
                embedded_chunks=embedded_chunks,
                bm25_retriever=bm25_retriever,
                client=client,
                top_k=2,
                candidate_k=3,
                reranker=reranker,
            )

    results = run_async(scenario())

    assert len(reranker_calls) == 1
    assert reranker_calls[0][0] == "Diabetes"
    assert len(reranker_calls[0][1]) == 3

    expected_order = [candidate.chunk.chunk_id for candidate in reversed(reranker_calls[0][1])]
    actual_order = [chunk.chunk.chunk_id for chunk, _ in results]

    assert actual_order == expected_order[:2]
    assert [score for _, score in results] == [1.0, 2.0]


def test_hybrid_search_boosts_chunks_found_by_both_retrievers() -> None:
    requests = []

    async def scenario():
        embedded_chunks, bm25_retriever = create_retrieval_data()

        async with create_client(
            {"embedding": create_embedding(1.0, 0.0)},
            requests,
        ) as client:
            return await search_hybrid_chunks(
                query="Diabetes",
                embedded_chunks=embedded_chunks,
                bm25_retriever=bm25_retriever,
                client=client,
                rrf_k=60,
            )

    results = run_async(scenario())
    scores = {chunk.chunk.chunk_index: score for chunk, score in results}

    assert scores[0] > 0
    assert scores[2] > 0
    assert scores[1] > 0


def test_hybrid_search_ignores_lexical_chunks_missing_from_vector_collection() -> None:
    requests = []

    async def scenario():
        embedded_chunks, _ = create_retrieval_data()

        extra_chunk = create_chunk(
            3,
            "Diabetes clinical research and glucose treatment.",
        )
        bm25_retriever = BM25Retriever([item.chunk for item in embedded_chunks] + [extra_chunk])

        async with create_client(
            {"embedding": create_embedding(1.0, 0.0)},
            requests,
        ) as client:
            return await search_hybrid_chunks(
                query="Diabetes",
                embedded_chunks=embedded_chunks,
                bm25_retriever=bm25_retriever,
                client=client,
            )

    results = run_async(scenario())

    assert all(chunk.chunk.chunk_index != 3 for chunk, _ in results)


def test_hybrid_search_returns_empty_list_for_empty_collection() -> None:
    requests = []

    async def scenario():
        bm25_retriever = BM25Retriever([])

        async with create_client(
            {"embedding": create_embedding(1.0, 0.0)},
            requests,
        ) as client:
            return await search_hybrid_chunks(
                query="Diabetes",
                embedded_chunks=[],
                bm25_retriever=bm25_retriever,
                client=client,
            )

    results = run_async(scenario())

    assert results == []
    assert requests == []


@pytest.mark.parametrize("query", ["", "   "])
def test_hybrid_search_rejects_empty_query(query: str) -> None:
    requests = []

    async def scenario():
        embedded_chunks, bm25_retriever = create_retrieval_data()

        async with create_client(
            {"embedding": create_embedding(1.0, 0.0)},
            requests,
        ) as client:
            return await search_hybrid_chunks(
                query=query,
                embedded_chunks=embedded_chunks,
                bm25_retriever=bm25_retriever,
                client=client,
            )

    with pytest.raises(ValueError, match="Query must not be empty"):
        run_async(scenario())

    assert requests == []


@pytest.mark.parametrize(
    ("parameter", "value", "message"),
    [
        ("top_k", 0, "top_k"),
        ("candidate_k", 0, "candidate_k"),
        ("rrf_k", 0, "rrf_k"),
    ],
)
def test_hybrid_search_rejects_invalid_parameters(
    parameter: str,
    value: int,
    message: str,
) -> None:
    requests = []

    async def scenario(client: httpx.AsyncClient):
        embedded_chunks, bm25_retriever = create_retrieval_data()

        kwargs = {
            "query": "Diabetes",
            "embedded_chunks": embedded_chunks,
            "bm25_retriever": bm25_retriever,
            "client": client,
            parameter: value,
        }

        return await search_hybrid_chunks(**kwargs)

    async def run_scenario():
        async with create_client(
            {"embedding": create_embedding(1.0, 0.0)},
            requests,
        ) as client:
            return await scenario(client)

    with pytest.raises(ValueError, match=message):
        run_async(run_scenario())

    assert requests == []


def test_hybrid_search_integrates_ollama_reranker() -> None:
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        requests.append((request.url.path, payload))

        if request.url.path == "/api/embeddings":
            return httpx.Response(
                200,
                json={"embedding": create_embedding(1.0, 0.0)},
            )

        if request.url.path == "/api/generate":
            return httpx.Response(
                200,
                json={
                    "response": json.dumps(
                        {
                            "rankings": [
                                {
                                    "chunk_id": "pubmed:123:chunk:1",
                                    "relevance_score": 0.95,
                                },
                                {
                                    "chunk_id": "pubmed:123:chunk:0",
                                    "relevance_score": 0.80,
                                },
                                {
                                    "chunk_id": "pubmed:123:chunk:2",
                                    "relevance_score": 0.60,
                                },
                            ]
                        }
                    )
                },
            )

        return httpx.Response(404)

    async def scenario():
        embedded_chunks, bm25_retriever = create_retrieval_data()

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            reranker = OllamaReranker(client=client)

            return await search_hybrid_chunks(
                query="Diabetes treatment",
                embedded_chunks=embedded_chunks,
                bm25_retriever=bm25_retriever,
                client=client,
                top_k=2,
                candidate_k=3,
                reranker=reranker,
            )

    results = run_async(scenario())

    assert [chunk.chunk.chunk_index for chunk, _ in results] == [1, 0]
    assert [score for _, score in results] == [0.95, 0.80]

    assert [path for path, _ in requests] == [
        "/api/embeddings",
        "/api/generate",
    ]
