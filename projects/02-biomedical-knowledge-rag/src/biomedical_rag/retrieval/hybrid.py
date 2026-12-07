"""Combine BM25 and vector retrieval using Reciprocal Rank Fusion."""

from collections.abc import Awaitable, Callable
from datetime import date
from typing import Any

import httpx

from biomedical_rag.retrieval.bm25 import BM25Retriever
from biomedical_rag.retrieval.metadata import filter_embedded_chunks
from biomedical_rag.retrieval.service import search_biomedical_chunks
from biomedical_rag.schemas.embedded_chunk import EmbeddedChunk


async def search_hybrid_chunks(
    query: str,
    embedded_chunks: list[EmbeddedChunk],
    bm25_retriever: BM25Retriever,
    client: httpx.AsyncClient,
    top_k: int = 5,
    candidate_k: int = 20,
    rrf_k: int = 60,
    source: str | None = None,
    published_from: date | None = None,
    published_to: date | None = None,
    metadata: dict[str, Any] | None = None,
    reranker: (
        Callable[
            [str, list[EmbeddedChunk]],
            Awaitable[list[tuple[EmbeddedChunk, float]]],
        ]
        | None
    ) = None,
) -> list[tuple[EmbeddedChunk, float]]:
    """Combine filtered BM25 and vector rankings using Reciprocal Rank Fusion."""

    normalized_query = query.strip()

    if not normalized_query:
        raise ValueError("Query must not be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if candidate_k <= 0:
        raise ValueError("candidate_k must be greater than zero.")

    if rrf_k <= 0:
        raise ValueError("rrf_k must be greater than zero.")

    filtered_chunks = filter_embedded_chunks(
        embedded_chunks=embedded_chunks,
        source=source,
        published_from=published_from,
        published_to=published_to,
        metadata=metadata,
    )

    if not filtered_chunks:
        return []

    chunks_by_id = {
        embedded_chunk.chunk.chunk_id: embedded_chunk for embedded_chunk in filtered_chunks
    }

    allowed_chunk_ids = set(chunks_by_id)

    vector_results = await search_biomedical_chunks(
        query=normalized_query,
        embedded_chunks=filtered_chunks,
        client=client,
        top_k=candidate_k,
    )

    lexical_results = bm25_retriever.search(
        query=normalized_query,
        top_k=candidate_k,
        allowed_chunk_ids=allowed_chunk_ids,
    )

    fused_scores: dict[str, float] = {}

    for rank, (embedded_chunk, _) in enumerate(vector_results, start=1):
        chunk_id = embedded_chunk.chunk.chunk_id
        fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + (1.0 / (rrf_k + rank))

    for rank, (document_chunk, _) in enumerate(lexical_results, start=1):
        chunk_id = document_chunk.chunk_id

        if chunk_id in chunks_by_id:
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + (1.0 / (rrf_k + rank))

    ranked_ids = sorted(
        fused_scores,
        key=lambda chunk_id: fused_scores[chunk_id],
        reverse=True,
    )

    candidates = [chunks_by_id[chunk_id] for chunk_id in ranked_ids[:candidate_k]]

    if reranker is not None:
        reranked_results = await reranker(normalized_query, candidates)
        return reranked_results[:top_k]

    return [(chunks_by_id[chunk_id], fused_scores[chunk_id]) for chunk_id in ranked_ids[:top_k]]
