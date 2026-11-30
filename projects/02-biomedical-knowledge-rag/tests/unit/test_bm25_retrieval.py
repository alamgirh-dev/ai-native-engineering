"""Unit tests for the BM25 biomedical retrieval implementation."""

import pytest

from biomedical_rag.retrieval.bm25 import BM25Retriever
from biomedical_rag.schemas.chunk import DocumentChunk


def create_chunk(
    chunk_index: int,
    content: str,
) -> DocumentChunk:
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


def test_search_returns_relevant_chunks_in_ranked_order() -> None:
    chunks = [
        create_chunk(0, "Hypertension is a common cardiovascular condition."),
        create_chunk(1, "Diabetes is associated with elevated blood glucose."),
        create_chunk(2, "Diabetes treatment includes lifestyle interventions."),
    ]

    retriever = BM25Retriever(chunks)

    results = retriever.search("diabetes")

    assert len(results) == 2
    assert {chunk.chunk_index for chunk, _ in results} == {1, 2}
    assert all(score != 0.0 for _, score in results)


def test_search_is_case_insensitive() -> None:
    chunks = [
        create_chunk(0, "Diabetes research and clinical outcomes."),
        create_chunk(1, "Hypertension research findings."),
    ]

    retriever = BM25Retriever(chunks)

    results = retriever.search("DIABETES")

    assert len(results) == 1
    assert results[0][0].chunk_index == 0


def test_search_respects_top_k() -> None:
    chunks = [
        create_chunk(0, "Diabetes and cardiovascular disease."),
        create_chunk(1, "Diabetes and kidney disease."),
        create_chunk(2, "Diabetes and neurological complications."),
    ]

    retriever = BM25Retriever(chunks)

    results = retriever.search("diabetes", top_k=2)

    assert len(results) == 2


def test_search_returns_empty_list_when_no_terms_match() -> None:
    chunks = [
        create_chunk(0, "Diabetes research findings."),
        create_chunk(1, "Hypertension treatment outcomes."),
    ]

    retriever = BM25Retriever(chunks)

    assert retriever.search("oncology") == []


def test_search_returns_empty_list_for_empty_corpus() -> None:
    retriever = BM25Retriever([])

    assert retriever.search("diabetes") == []


def test_search_returns_empty_list_for_punctuation_only_query() -> None:
    chunks = [create_chunk(0, "Diabetes research findings.")]

    retriever = BM25Retriever(chunks)

    assert retriever.search("!!! ???") == []


def test_retriever_ignores_chunks_without_searchable_tokens() -> None:
    chunks = [
        create_chunk(0, "!!! ???"),
        create_chunk(1, "Diabetes research findings."),
    ]

    retriever = BM25Retriever(chunks)

    results = retriever.search("diabetes")

    assert len(results) == 1
    assert results[0][0].chunk_index == 1


@pytest.mark.parametrize("query", ["", "   "])
def test_search_rejects_empty_query(query: str) -> None:
    retriever = BM25Retriever([create_chunk(0, "Diabetes research findings.")])

    with pytest.raises(ValueError, match="Query must not be empty"):
        retriever.search(query)


def test_search_rejects_invalid_top_k() -> None:
    retriever = BM25Retriever([create_chunk(0, "Diabetes research findings.")])

    with pytest.raises(ValueError, match="top_k must be greater than zero"):
        retriever.search("diabetes", top_k=0)
