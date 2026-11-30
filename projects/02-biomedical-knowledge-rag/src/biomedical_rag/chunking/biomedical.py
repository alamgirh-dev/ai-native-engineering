"""Chunk biomedical documents into overlapping, searchable text segments."""

import re

from biomedical_rag.schemas.chunk import DocumentChunk
from biomedical_rag.schemas.document import BiomedicalDocument


def _split_into_sentences(text: str) -> list[str]:
    """Split text into sentences while normalizing whitespace."""

    paragraphs = [" ".join(part.split()) for part in text.splitlines() if part.strip()]
    sentences = []

    for paragraph in paragraphs:
        sentences.extend(
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", paragraph)
            if sentence.strip()
        )

    return sentences


def _split_long_sentence(sentence: str, chunk_size: int) -> list[str]:
    """Split a sentence that exceeds the chunk size into smaller segments."""

    words = sentence.split()
    segments = []
    current = ""

    for word in words:
        if len(word) > chunk_size:
            if current:
                segments.append(current)
                current = ""

            segments.extend(
                word[index : index + chunk_size] for index in range(0, len(word), chunk_size)
            )
            continue

        candidate = f"{current} {word}".strip()

        if current and len(candidate) > chunk_size:
            segments.append(current)
            current = word
        else:
            current = candidate

    if current:
        segments.append(current)

    return segments


def chunk_biomedical_document(
    document: BiomedicalDocument,
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[DocumentChunk]:
    """Create sentence-aware, overlapping chunks from a biomedical abstract."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")

    sentences = _split_into_sentences(document.abstract)

    if not sentences:
        return []

    segments = []

    for sentence in sentences:
        if len(sentence) > chunk_size:
            segments.extend(_split_long_sentence(sentence, chunk_size))
        else:
            segments.append(sentence)

    chunks = []
    start = 0

    while start < len(segments):
        current_segments = []
        current_length = 0
        end = start

        while end < len(segments):
            segment = segments[end]
            candidate_length = current_length + len(segment) + (1 if current_segments else 0)

            if current_segments and candidate_length > chunk_size:
                break

            current_segments.append(segment)
            current_length = candidate_length
            end += 1

        content = " ".join(current_segments)
        chunk_index = len(chunks)

        chunks.append(
            DocumentChunk(
                chunk_id=f"{document.document_id}:chunk:{chunk_index}",
                document_id=document.document_id,
                chunk_index=chunk_index,
                content=content,
                title=document.title,
                source=document.source,
                source_id=document.source_id,
                published_date=document.published_date,
                url=document.url,
                metadata=document.metadata,
            )
        )

        if end >= len(segments):
            break

        next_start = end
        overlap_length = 0

        while next_start > start:
            previous_segment = segments[next_start - 1]
            additional_length = len(previous_segment) + (1 if overlap_length else 0)

            if overlap_length + additional_length > overlap:
                break

            overlap_length += additional_length
            next_start -= 1

        start = next_start if next_start > start else end

    return chunks
