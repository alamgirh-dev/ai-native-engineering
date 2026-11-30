"""Orchestrate embedding generation for biomedical document chunks."""

import httpx

from biomedical_rag.embeddings.ollama import EMBEDDING_MODEL, embed_document
from biomedical_rag.schemas.chunk import DocumentChunk
from biomedical_rag.schemas.embedded_chunk import EmbeddedChunk


async def embed_chunks(
    chunks: list[DocumentChunk],
    client: httpx.AsyncClient,
) -> list[EmbeddedChunk]:
    """Generate embeddings for document chunks sequentially."""

    embedded_chunks = []

    for chunk in chunks:
        embedding = await embed_document(chunk.content, client)

        embedded_chunks.append(
            EmbeddedChunk(
                chunk=chunk,
                embedding=embedding,
                model_name=EMBEDDING_MODEL,
            )
        )
    return embedded_chunks
