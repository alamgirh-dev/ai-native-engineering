"""Unit tests for biomedical metadata filtering."""

from datetime import date

import pytest

from biomedical_rag.retrieval.metadata import filter_embedded_chunks
from biomedical_rag.schemas.chunk import DocumentChunk
from biomedical_rag.schemas.embedded_chunk import EmbeddedChunk


def create_embedded_chunk(
    chunk_index: int,
    source: str = "PubMed",
    published_date: date | None = None,
    metadata: dict | None = None,
) -> EmbeddedChunk:
    """Create an embedded chunk with configurable metadata."""

    chunk = DocumentChunk(
        chunk_id=f"pubmed:123:chunk:{chunk_index}",
        document_id=f"pubmed:{chunk_index}",
        chunk_index=chunk_index,
        content=f"Biomedical research content {chunk_index}.",
        title=f"Example study {chunk_index}",
        source=source,
        source_id=str(chunk_index),
        published_date=published_date,
        metadata=metadata or {},
    )

    return EmbeddedChunk(
        chunk=chunk,
        embedding=[1.0, 0.0],
        model_name="nomic-embed-text:v1.5",
    )


@pytest.fixture
def embedded_chunks() -> list[EmbeddedChunk]:
    """Provide biomedical chunks with different metadata."""

    return [
        create_embedded_chunk(
            0,
            source="PubMed",
            published_date=date(2022, 5, 10),
            metadata={"publication_type": "Clinical Trial", "open_access": True},
        ),
        create_embedded_chunk(
            1,
            source="PubMed",
            published_date=date(2023, 8, 15),
            metadata={"publication_type": "Review", "open_access": False},
        ),
        create_embedded_chunk(
            2,
            source="Europe PMC",
            published_date=date(2024, 2, 20),
            metadata={"publication_type": "Clinical Trial", "open_access": True},
        ),
        create_embedded_chunk(
            3,
            source="PubMed",
            published_date=None,
            metadata={"publication_type": "Review", "open_access": True},
        ),
    ]


def test_filter_returns_all_chunks_without_filters(
    embedded_chunks: list[EmbeddedChunk],
) -> None:
    results = filter_embedded_chunks(embedded_chunks)

    assert results == embedded_chunks


def test_filter_by_source_case_insensitively(
    embedded_chunks: list[EmbeddedChunk],
) -> None:
    results = filter_embedded_chunks(
        embedded_chunks,
        source="pubmed",
    )

    assert [item.chunk.chunk_index for item in results] == [0, 1, 3]


def test_filter_by_inclusive_publication_date_range(
    embedded_chunks: list[EmbeddedChunk],
) -> None:
    results = filter_embedded_chunks(
        embedded_chunks,
        published_from=date(2022, 5, 10),
        published_to=date(2023, 8, 15),
    )

    assert [item.chunk.chunk_index for item in results] == [0, 1]


def test_filter_by_publication_start_date(
    embedded_chunks: list[EmbeddedChunk],
) -> None:
    results = filter_embedded_chunks(
        embedded_chunks,
        published_from=date(2023, 1, 1),
    )

    assert [item.chunk.chunk_index for item in results] == [1, 2]


def test_filter_by_metadata(
    embedded_chunks: list[EmbeddedChunk],
) -> None:
    results = filter_embedded_chunks(
        embedded_chunks,
        metadata={"publication_type": "Clinical Trial"},
    )

    assert [item.chunk.chunk_index for item in results] == [0, 2]


def test_filter_combines_all_conditions_with_and_logic(
    embedded_chunks: list[EmbeddedChunk],
) -> None:
    results = filter_embedded_chunks(
        embedded_chunks,
        source="PubMed",
        published_from=date(2022, 1, 1),
        published_to=date(2023, 12, 31),
        metadata={
            "publication_type": "Clinical Trial",
            "open_access": True,
        },
    )

    assert [item.chunk.chunk_index for item in results] == [0]


def test_date_filter_excludes_chunks_without_publication_date(
    embedded_chunks: list[EmbeddedChunk],
) -> None:
    results = filter_embedded_chunks(
        embedded_chunks,
        published_from=date(2022, 1, 1),
    )

    assert all(item.chunk.published_date is not None for item in results)
    assert 3 not in [item.chunk.chunk_index for item in results]


def test_filter_rejects_invalid_publication_date_range(
    embedded_chunks: list[EmbeddedChunk],
) -> None:
    with pytest.raises(ValueError, match="published_from"):
        filter_embedded_chunks(
            embedded_chunks,
            published_from=date(2024, 1, 1),
            published_to=date(2023, 1, 1),
        )
