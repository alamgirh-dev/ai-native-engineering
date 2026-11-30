"""Unit tests for biomedical document chunking."""

import pytest

from biomedical_rag.chunking.biomedical import chunk_biomedical_document
from biomedical_rag.schemas.document import BiomedicalDocument


def create_document(abstract: str) -> BiomedicalDocument:
    """Create a biomedical document for chunking tests."""

    return BiomedicalDocument(
        document_id="pubmed:123",
        title="Example biomedical study",
        abstract=abstract,
        source="PubMed",
        source_id="123",
    )


def test_chunk_biomedical_document_splits_and_overlaps_sentences() -> None:
    document = create_document("First sentence. Second sentence. Third sentence.")

    chunks = chunk_biomedical_document(document, chunk_size=35, overlap=16)

    assert len(chunks) == 2
    assert chunks[0].content == "First sentence. Second sentence."
    assert chunks[1].content == "Second sentence. Third sentence."


def test_chunk_biomedical_document_respects_chunk_size_for_long_sentence() -> None:
    document = create_document(
        "A very long biomedical sentence containing many words "
        "that must be split into smaller segments."
    )

    chunks = chunk_biomedical_document(document, chunk_size=25, overlap=5)

    assert len(chunks) > 1
    assert all(len(chunk.content) <= 25 for chunk in chunks)


def test_chunk_biomedical_document_splits_oversized_word() -> None:
    document = create_document("abcdefgh")

    chunks = chunk_biomedical_document(document, chunk_size=5, overlap=0)

    assert [chunk.content for chunk in chunks] == ["abcde", "fgh"]


def test_chunk_biomedical_document_preserves_document_metadata() -> None:
    document = create_document("A biomedical research finding.")

    chunks = chunk_biomedical_document(document)

    assert len(chunks) == 1

    chunk = chunks[0]

    assert chunk.document_id == document.document_id
    assert chunk.title == document.title
    assert chunk.source == document.source
    assert chunk.source_id == document.source_id
    assert chunk.url == document.url
    assert chunk.metadata == document.metadata


def test_chunk_biomedical_document_generates_sequential_chunk_ids() -> None:
    document = create_document("First sentence. Second sentence. Third sentence.")

    chunks = chunk_biomedical_document(document, chunk_size=20, overlap=0)

    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert [chunk.chunk_id for chunk in chunks] == [
        f"{document.document_id}:chunk:{index}" for index in range(len(chunks))
    ]


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [
        (0, 0),
        (-1, 0),
        (10, -1),
        (10, 10),
        (10, 11),
    ],
)
def test_chunk_biomedical_document_rejects_invalid_configuration(
    chunk_size: int,
    overlap: int,
) -> None:
    document = create_document("A biomedical research finding.")

    with pytest.raises(ValueError):
        chunk_biomedical_document(
            document,
            chunk_size=chunk_size,
            overlap=overlap,
        )
