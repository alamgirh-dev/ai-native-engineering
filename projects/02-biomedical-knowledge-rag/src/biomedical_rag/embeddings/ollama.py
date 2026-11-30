"""Generate document and query embeddings using a local Ollama model."""

import math

import httpx

OLLAMA_EMBEDDINGS_URL = "http://localhost:11434/api/embeddings"
EMBEDDING_MODEL = "nomic-embed-text:v1.5"
EMBEDDING_DIMENSION = 768


async def _embed_text(
    text: str,
    task_prefix: str,
    client: httpx.AsyncClient,
) -> list[float]:
    """Generate and validate one embedding vector."""

    normalized_text = text.strip()

    if not normalized_text:
        raise ValueError("Text must not be empty.")

    response = await client.post(
        OLLAMA_EMBEDDINGS_URL,
        json={
            "model": EMBEDDING_MODEL,
            "prompt": f"{task_prefix}: {normalized_text}",
        },
    )
    response.raise_for_status()

    payload = response.json()

    if not isinstance(payload, dict):
        raise TypeError("Ollama returned an invalid response.")

    embedding = payload.get("embedding")

    if not isinstance(embedding, list):
        raise TypeError("Ollama response does not contain a valid embedding.")

    if len(embedding) != EMBEDDING_DIMENSION:
        raise ValueError(f"Expected {EMBEDDING_DIMENSION} dimensions, received {len(embedding)}.")

    if any(
        isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
        for value in embedding
    ):
        raise ValueError("Embedding contains invalid numeric values.")

    return [float(value) for value in embedding]


async def embed_document(
    text: str,
    client: httpx.AsyncClient,
) -> list[float]:
    """Generate an embedding for a document chunk."""

    return await _embed_text(text, "search_document", client)


async def embed_query(
    text: str,
    client: httpx.AsyncClient,
) -> list[float]:
    """Generate an embedding for a search query."""

    return await _embed_text(text, "search_query", client)
