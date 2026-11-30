"""Unit tests for metadata-filtered BM25 retrieval."""

from biomedical_rag.retrieval.bm25 import BM25Retriever
from biomedical_rag.schemas.chunk import DocumentChunk


def create_chunk(chunk_id: str, content: str) -> DocumentChunk:
    """Create a biomedical document chunk for BM25 tests."""

    return DocumentChunk(
        chunk_id=chunk_id,
        document_id=f"pubmed:{chunk_id}",
        chunk_index=0,
        content=content,
        title=f"Study {chunk_id}",
        source="PubMed",
        source_id=chunk_id,
    )


def create_retriever() -> BM25Retriever:
    """Create a BM25 retriever with three biomedical chunks."""

    return BM25Retriever(
        [
            create_chunk(
                "1",
                "Diabetes treatment and glucose control in clinical trials.",
            ),
            create_chunk(
                "2",
                "Diabetes management through lifestyle interventions.",
            ),
            create_chunk(
                "3",
                "Cancer treatment and oncology research findings.",
            ),
        ]
    )


def test_search_filters_by_allowed_chunk_ids() -> None:
    retriever = create_retriever()

    results = retriever.search(
        query="diabetes treatment",
        allowed_chunk_ids={"2"},
    )

    assert [chunk.chunk_id for chunk, _ in results] == ["2"]


def test_search_applies_top_k_after_filtering() -> None:
    retriever = create_retriever()

    results = retriever.search(
        query="diabetes",
        top_k=2,
        allowed_chunk_ids={"1", "2"},
    )

    assert len(results) == 2
    assert {chunk.chunk_id for chunk, _ in results} == {"1", "2"}


def test_search_returns_empty_list_for_empty_allowed_ids() -> None:
    retriever = create_retriever()

    results = retriever.search(
        query="diabetes",
        allowed_chunk_ids=set(),
    )

    assert results == []
