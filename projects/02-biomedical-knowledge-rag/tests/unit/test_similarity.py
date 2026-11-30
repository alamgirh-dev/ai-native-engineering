"""Unit tests for biomedical vector similarity and retrieval."""

import math

import pytest

from biomedical_rag.retrieval.similarity import (
    cosine_similarity,
    retrieve_by_similarity,
)
from biomedical_rag.schemas.chunk import DocumentChunk
from biomedical_rag.schemas.embedded_chunk import EmbeddedChunk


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


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ([1.0, 0.0], [1.0, 0.0], 1.0),
        ([1.0, 0.0], [0.0, 1.0], 0.0),
        ([1.0, 0.0], [-1.0, 0.0], -1.0),
        ([1.0, 1.0], [1.0, 1.0], 1.0),
    ],
)
def test_cosine_similarity_returns_expected_value(
    first: list[float],
    second: list[float],
    expected: float,
) -> None:
    assert math.isclose(cosine_similarity(first, second), expected)


def test_cosine_similarity_returns_zero_for_zero_vector() -> None:
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ([], [1.0, 0.0]),
        ([1.0, 0.0], []),
    ],
)
def test_cosine_similarity_rejects_empty_embeddings(
    first: list[float],
    second: list[float],
) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        cosine_similarity(first, second)


def test_cosine_similarity_rejects_mismatched_dimensions() -> None:
    with pytest.raises(ValueError, match="dimensions must match"):
        cosine_similarity([1.0, 0.0], [1.0])


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), float("-inf"), True],
)
def test_cosine_similarity_rejects_invalid_values(
    invalid_value: float | bool,
) -> None:
    with pytest.raises(ValueError, match="finite numeric values"):
        cosine_similarity([1.0, invalid_value], [1.0, 0.0])


def test_retrieve_by_similarity_returns_descending_ranked_chunks() -> None:
    chunks = [
        create_embedded_chunk(0, [0.0, 1.0]),
        create_embedded_chunk(1, [1.0, 0.0]),
        create_embedded_chunk(2, [0.8, 0.6]),
    ]

    results = retrieve_by_similarity([1.0, 0.0], chunks)

    assert [item.chunk.chunk_index for item, _ in results] == [1, 2, 0]
    assert results[0][1] == 1.0
    assert math.isclose(results[1][1], 0.8)
    assert results[2][1] == 0.0


def test_retrieve_by_similarity_respects_top_k() -> None:
    chunks = [
        create_embedded_chunk(0, [1.0, 0.0]),
        create_embedded_chunk(1, [0.0, 1.0]),
        create_embedded_chunk(2, [0.8, 0.6]),
    ]

    results = retrieve_by_similarity([1.0, 0.0], chunks, top_k=2)

    assert len(results) == 2
    assert [item.chunk.chunk_index for item, _ in results] == [0, 2]


def test_retrieve_by_similarity_returns_empty_list_for_no_chunks() -> None:
    results = retrieve_by_similarity([1.0, 0.0], [])

    assert results == []


def test_retrieve_by_similarity_rejects_invalid_top_k() -> None:
    with pytest.raises(ValueError, match="top_k must be greater than zero"):
        retrieve_by_similarity([1.0, 0.0], [], top_k=0)


def test_retrieve_by_similarity_rejects_mismatched_dimensions() -> None:
    chunks = [create_embedded_chunk(0, [1.0, 0.0, 0.0])]

    with pytest.raises(ValueError, match="dimensions must match"):
        retrieve_by_similarity([1.0, 0.0], chunks)
