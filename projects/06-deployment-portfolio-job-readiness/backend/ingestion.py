"""Document text ingestion using local Ollama embeddings and PostgreSQL."""

import os
import re

from backend.database import initialize_database, store_chunks
from backend.ollama_client import embed_text

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://127.0.0.1:11434",
)
EMBEDDING_MODEL = os.getenv(
    "OLLAMA_EMBEDDING_MODEL",
    "nomic-embed-text:v1.5",
)
EMBEDDING_TIMEOUT_SECONDS = 120


def clean_text(text: str) -> str:
    """Normalize document text before chunking."""

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Document text must not be empty.")

    text = text.replace("\x00", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def chunk_text(
    text: str,
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[str]:
    """Split text into overlapping chunks."""

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be smaller than chunk size.")

    cleaned = clean_text(text)
    chunks: list[str] = []
    start = 0

    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))

        if end < len(cleaned):
            boundary = cleaned.rfind("\n", start + chunk_size // 2, end)
            if boundary > start:
                end = boundary

        content = cleaned[start:end].strip()

        if content:
            chunks.append(content)

        if end >= len(cleaned):
            break

        start = max(end - chunk_overlap, start + 1)

    return chunks


def ingest_text(
    source: str,
    text: str,
    metadata: dict | None = None,
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> dict[str, int | str]:
    """Clean, chunk, embed, and store a text document."""

    if not isinstance(source, str) or not source.strip():
        raise ValueError("Document source must not be empty.")

    if metadata is None:
        metadata = {}

    if not isinstance(metadata, dict):
        raise TypeError("Document metadata must be a dictionary.")

    chunks = chunk_text(
        text,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    initialize_database()

    records = []

    for index, content in enumerate(chunks):
        embedding = embed_text(
            content,
            base_url=OLLAMA_BASE_URL,
            model=EMBEDDING_MODEL,
            timeout_seconds=EMBEDDING_TIMEOUT_SECONDS,
        )

        records.append(
            {
                "source": source.strip(),
                "chunk_index": index,
                "content": content,
                "metadata": metadata,
                "embedding": embedding,
            }
        )

    stored = store_chunks(records)

    return {
        "source": source.strip(),
        "chunks_stored": stored,
    }
