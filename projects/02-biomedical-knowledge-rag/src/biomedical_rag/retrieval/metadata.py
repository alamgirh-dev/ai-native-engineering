"""Filter biomedical embedded chunks using document metadata."""

from collections.abc import Sequence
from datetime import date
from typing import Any

from biomedical_rag.schemas.embedded_chunk import EmbeddedChunk


def filter_embedded_chunks(
    embedded_chunks: Sequence[EmbeddedChunk],
    source: str | None = None,
    published_from: date | None = None,
    published_to: date | None = None,
    metadata: dict[str, Any] | None = None,
) -> list[EmbeddedChunk]:
    """Filter embedded chunks using combined metadata conditions."""

    if published_from and published_to and published_from > published_to:
        raise ValueError("published_from must not be later than published_to.")

    normalized_source = source.strip().casefold() if source else None

    if source is not None and not normalized_source:
        raise ValueError("source must not be empty.")

    metadata_filters = metadata or {}

    filtered_chunks = []

    for embedded_chunk in embedded_chunks:
        document = embedded_chunk.chunk

        if normalized_source and document.source.casefold() != normalized_source:
            continue

        publication_date = document.published_date

        if published_from or published_to:
            if publication_date is None:
                continue

            if published_from and publication_date < published_from:
                continue

            if published_to and publication_date > published_to:
                continue

        if any(
            document.metadata.get(key) != expected_value
            for key, expected_value in metadata_filters.items()
        ):
            continue

        filtered_chunks.append(embedded_chunk)

    return filtered_chunks
