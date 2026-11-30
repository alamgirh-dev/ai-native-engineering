"""Rank biomedical document chunks by cosine similarity."""

import math
from collections.abc import Sequence

from biomedical_rag.schemas.embedded_chunk import EmbeddedChunk


def _validate_embedding(embedding: Sequence[float], name: str) -> None:
    """Validate an embedding vector."""

    if not embedding:
        raise ValueError(f"{name} must not be empty.")

    if any(
        isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
        for value in embedding
    ):
        raise ValueError(f"{name} must contain only finite numeric values.")


def cosine_similarity(
    first: Sequence[float],
    second: Sequence[float],
) -> float:
    """Calculate cosine similarity between two embedding vectors."""

    _validate_embedding(first, "First embedding")
    _validate_embedding(second, "Second embedding")

    if len(first) != len(second):
        raise ValueError("Embedding dimensions must match.")

    first_norm = math.sqrt(math.fsum(value * value for value in first))
    second_norm = math.sqrt(math.fsum(value * value for value in second))

    if first_norm == 0.0 or second_norm == 0.0:
        return 0.0

    dot_product = math.fsum(
        first_value * second_value for first_value, second_value in zip(first, second, strict=True)
    )

    return dot_product / (first_norm * second_norm)


def retrieve_by_similarity(
    query_embedding: Sequence[float],
    embedded_chunks: Sequence[EmbeddedChunk],
    top_k: int = 5,
) -> list[tuple[EmbeddedChunk, float]]:
    """Return the most similar chunks in descending similarity order."""

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    _validate_embedding(query_embedding, "Query embedding")

    ranked_chunks = [
        (
            embedded_chunk,
            cosine_similarity(query_embedding, embedded_chunk.embedding),
        )
        for embedded_chunk in embedded_chunks
    ]

    ranked_chunks.sort(key=lambda item: item[1], reverse=True)

    return ranked_chunks[:top_k]
