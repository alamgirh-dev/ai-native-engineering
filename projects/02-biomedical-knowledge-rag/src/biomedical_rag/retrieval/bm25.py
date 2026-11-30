"""Retrieve biomedical document chunks using BM25 lexical ranking."""

import re
from collections.abc import Sequence

from rank_bm25 import BM25Okapi

from biomedical_rag.schemas.chunk import DocumentChunk


def _tokenize(text: str) -> list[str]:
    """Normalize text and extract searchable biomedical tokens."""

    return re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", text.lower())


class BM25Retriever:
    """Build and reuse an in-memory BM25 index for biomedical chunks."""

    def __init__(self, chunks: Sequence[DocumentChunk]) -> None:
        """Initialize the BM25 index from document chunks."""

        self._chunks: list[DocumentChunk] = []
        self._tokenized_corpus: list[list[str]] = []

        for chunk in chunks:
            tokens = _tokenize(chunk.content)

            if tokens:
                self._chunks.append(chunk)
                self._tokenized_corpus.append(tokens)

        self._index = BM25Okapi(self._tokenized_corpus) if self._tokenized_corpus else None

    def search(
        self,
        query: str,
        top_k: int = 5,
        allowed_chunk_ids: set[str] | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """Return the highest-ranked chunks matching a lexical query."""

        normalized_query = query.strip()

        if not normalized_query:
            raise ValueError("Query must not be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_tokens = _tokenize(normalized_query)

        if not query_tokens or self._index is None or allowed_chunk_ids == set():
            return []

        query_token_set = set(query_tokens)
        scores = self._index.get_scores(query_tokens)

        ranked_results = [
            (chunk, float(score))
            for chunk, document_tokens, score in zip(
                self._chunks,
                self._tokenized_corpus,
                scores,
                strict=True,
            )
            if query_token_set.intersection(document_tokens)
            and (allowed_chunk_ids is None or chunk.chunk_id in allowed_chunk_ids)
        ]

        ranked_results.sort(key=lambda item: item[1], reverse=True)

        return ranked_results[:top_k]
