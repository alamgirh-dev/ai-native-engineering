"""Orchestrate query embedding and biomedical vector retrieval."""

from collections.abc import Sequence
from datetime import date
from typing import Any

import httpx

from biomedical_rag.embeddings.ollama import embed_query
from biomedical_rag.retrieval.metadata import filter_embedded_chunks
from biomedical_rag.retrieval.similarity import retrieve_by_similarity
from biomedical_rag.schemas.embedded_chunk import EmbeddedChunk


async def search_biomedical_chunks(
    query: str,
    embedded_chunks: Sequence[EmbeddedChunk],
    client: httpx.AsyncClient,
    top_k: int = 5,
    source: str | None = None,
    published_from: date | None = None,
    published_to: date | None = None,
    metadata: dict[str, Any] | None = None,
) -> list[tuple[EmbeddedChunk, float]]:
    """Find relevant biomedical chunks after applying metadata filters."""

    normalized_query = query.strip()

    if not normalized_query:
        raise ValueError("Query must not be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    filtered_chunks = filter_embedded_chunks(
        embedded_chunks=embedded_chunks,
        source=source,
        published_from=published_from,
        published_to=published_to,
        metadata=metadata,
    )

    if not filtered_chunks:
        return []

    query_embedding = await embed_query(normalized_query, client)

    return retrieve_by_similarity(
        query_embedding=query_embedding,
        embedded_chunks=filtered_chunks,
        top_k=top_k,
    )
