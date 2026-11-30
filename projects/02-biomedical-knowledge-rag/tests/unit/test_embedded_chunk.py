"""Unit tests for the embedded biomedical chunk schema."""

import pytest
from pydantic import ValidationError

from biomedical_rag.schemas.chunk import DocumentChunk
from biomedical_rag.schemas.embedded_chunk import EmbeddedChunk


def create_chunk() -> DocumentChunk:
    """Create a biomedical document chunk for testing."""

    return DocumentChunk(
        chunk_id="pubmed:123:chunk:0",
        document_id="pubmed:123",
        chunk_index=0,
        content="Diabetes research.",
        title="Example study",
        source="PubMed",
        source_id="123",
    )


def test_embedded_chunk_accepts_valid_embedding() -> None:
    embedded_chunk = EmbeddedChunk(
        chunk=create_chunk(),
        embedding=[0.1] * 768,
        model_name="nomic-embed-text:v1.5",
    )

    assert len(embedded_chunk.embedding) == 768
    assert embedded_chunk.chunk.document_id == "pubmed:123"
    assert embedded_chunk.model_name == "nomic-embed-text:v1.5"


def test_embedded_chunk_rejects_empty_embedding() -> None:
    with pytest.raises(ValidationError):
        EmbeddedChunk(
            chunk=create_chunk(),
            embedding=[],
            model_name="nomic-embed-text:v1.5",
        )


@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf"), float("-inf")])
def test_embedded_chunk_rejects_non_finite_values(invalid_value: float) -> None:
    embedding = [0.1] * 767 + [invalid_value]

    with pytest.raises(ValidationError, match="Embedding values must be finite"):
        EmbeddedChunk(
            chunk=create_chunk(),
            embedding=embedding,
            model_name="nomic-embed-text:v1.5",
        )


def test_embedded_chunk_rejects_empty_model_name() -> None:
    with pytest.raises(ValidationError):
        EmbeddedChunk(
            chunk=create_chunk(),
            embedding=[0.1] * 768,
            model_name="",
        )
