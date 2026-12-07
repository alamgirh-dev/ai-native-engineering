"""Persistence helpers for normalized biomedical documents."""

import json
from pathlib import Path

from pydantic import ValidationError

from biomedical_rag.schemas.document import BiomedicalDocument


def save_biomedical_documents(
    documents: list[BiomedicalDocument],
    path: Path,
) -> None:
    """Serialize normalized biomedical documents as a JSON array."""

    serialized_documents = [document.model_dump(mode="json") for document in documents]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(serialized_documents, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_biomedical_documents(path: Path) -> list[BiomedicalDocument]:
    """Load and validate normalized biomedical documents from JSON."""

    try:
        raw_documents = json.loads(path.read_text(encoding="utf-8"))

    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid biomedical corpus JSON: {path}") from exc

    if not isinstance(raw_documents, list):
        raise TypeError("Biomedical corpus must be a JSON array.")
    try:
        return [BiomedicalDocument.model_validate(document) for document in raw_documents]
    except (ValidationError, TypeError) as exc:
        raise ValueError(f"Invalid biomedical document data in: {path}") from exc
