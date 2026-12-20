"""PostgreSQL document storage and hybrid retrieval."""

import math
import os
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from math import log
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

EMBEDDING_DIMENSION = 768
RRF_CONSTANT = 60
BM25_K1 = 1.5
BM25_B = 0.75


def _connect():
    """Open a PostgreSQL connection."""

    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise RuntimeError("DATABASE_URL environment variable is required.")

    return psycopg.connect(database_url)


def _vector_literal(embedding: list[float]) -> str:
    """Validate and serialize an embedding for pgvector."""

    if len(embedding) != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected {EMBEDDING_DIMENSION} embedding dimensions; "
            f"received {len(embedding)}."
        )

    values = []

    for value in embedding:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("Embedding values must be numeric.")

        if not math.isfinite(value):
            raise ValueError("Embedding contains a non-finite value.")

        values.append(str(float(value)))

    return "[" + ",".join(values) + "]"


def initialize_database() -> None:
    """Initialize the pgvector extension and document storage table."""

    with _connect() as connection, connection.cursor() as cursor:
        cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")

        cursor.execute(
            """
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id BIGSERIAL PRIMARY KEY,
                    source TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                    embedding VECTOR(768) NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    UNIQUE (source, chunk_index)
                )
                """
        )


def store_chunks(chunks: Iterable[Mapping[str, Any]]) -> int:
    """Insert or update document chunks and their embeddings."""

    rows = []

    for chunk in chunks:
        source = chunk.get("source")
        content = chunk.get("content")
        chunk_index = chunk.get("chunk_index")
        metadata = chunk.get("metadata", {})
        embedding = chunk.get("embedding")

        if not isinstance(source, str) or not source.strip():
            raise ValueError("Every chunk requires a non-empty source.")

        if not isinstance(content, str) or not content.strip():
            raise ValueError("Every chunk requires non-empty content.")

        if (
            isinstance(chunk_index, bool)
            or not isinstance(chunk_index, int)
            or chunk_index < 0
        ):
            raise ValueError("chunk_index must be a non-negative integer.")

        if not isinstance(metadata, dict):
            raise TypeError("Chunk metadata must be a dictionary.")

        if not isinstance(embedding, list):
            raise TypeError("Chunk embedding must be a list.")

        rows.append(
            (
                source.strip(),
                chunk_index,
                content.strip(),
                Jsonb(metadata),
                _vector_literal(embedding),
            )
        )

    if not rows:
        return 0

    with _connect() as connection, connection.cursor() as cursor:
        cursor.executemany(
            """
                INSERT INTO document_chunks
                    (source, chunk_index, content, metadata, embedding)
                VALUES (%s, %s, %s, %s, %s::vector)
                ON CONFLICT (source, chunk_index)
                DO UPDATE SET
                    content = EXCLUDED.content,
                    metadata = EXCLUDED.metadata,
                    embedding = EXCLUDED.embedding
                """,
            rows,
        )

    return len(rows)


def _tokens(text: str) -> list[str]:
    """Tokenize text for lexical ranking."""

    return re.findall(r"\w+", text.casefold(), flags=re.UNICODE)


def _bm25_rank(
    query: str,
    documents: list[dict[str, Any]],
) -> list[tuple[int, float]]:
    """Rank documents using BM25."""

    query_terms = set(_tokens(query))

    if not query_terms or not documents:
        return []

    tokenized = [_tokens(doc["content"]) for doc in documents]
    total_documents = len(documents)

    average_length = sum(len(tokens) for tokens in tokenized) / total_documents

    if average_length == 0:
        return []

    document_frequency = Counter(
        term for tokens in tokenized for term in query_terms.intersection(set(tokens))
    )

    rankings = []

    for document, tokens in zip(documents, tokenized):
        frequencies = Counter(tokens)
        document_length = len(tokens)
        score = 0.0

        for term in query_terms:
            frequency = frequencies[term]

            if frequency == 0:
                continue

            df = document_frequency[term]

            inverse_frequency = log(1 + (total_documents - df + 0.5) / (df + 0.5))

            normalization = BM25_K1 * (
                1 - BM25_B + BM25_B * document_length / average_length
            )

            score += (
                inverse_frequency
                * frequency
                * (BM25_K1 + 1)
                / (frequency + normalization)
            )

        if score > 0:
            rankings.append((document["id"], score))

    return sorted(rankings, key=lambda item: item[1], reverse=True)


def hybrid_search(
    query: str,
    query_embedding: list[float],
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Combine dense vector and BM25 rankings using reciprocal rank fusion."""

    if not query.strip():
        raise ValueError("Search query must not be empty.")

    if limit < 1:
        raise ValueError("Search limit must be greater than zero.")

    vector = _vector_literal(query_embedding)

    with _connect() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
                SELECT id, source, chunk_index, content, metadata
                FROM document_chunks
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
            (vector, limit * 5),
        )

        dense_rows = cursor.fetchall()

        cursor.execute(
            """
                SELECT id, source, chunk_index, content, metadata
                FROM document_chunks
                """
        )

        all_rows = cursor.fetchall()

    documents = [
        {
            "id": row[0],
            "source": row[1],
            "chunk_index": row[2],
            "content": row[3],
            "metadata": row[4],
        }
        for row in all_rows
    ]

    if not documents:
        return []

    records = {doc["id"]: doc for doc in documents}
    fused_scores: dict[int, float] = defaultdict(float)

    for rank, row in enumerate(dense_rows, start=1):
        fused_scores[row[0]] += 1.0 / (RRF_CONSTANT + rank)

    for rank, (document_id, _) in enumerate(
        _bm25_rank(query, documents)[: limit * 5],
        start=1,
    ):
        fused_scores[document_id] += 1.0 / (RRF_CONSTANT + rank)

    ranked = sorted(
        fused_scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    return [
        {**records[document_id], "score": score}
        for document_id, score in ranked[:limit]
    ]
