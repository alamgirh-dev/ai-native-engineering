"""Tests for the PubMed corpus ingestion and storage workflow."""

import asyncio
from datetime import date
from pathlib import Path

import pytest

import biomedical_rag.ingestion.service as ingestion_service
from biomedical_rag.schemas.document import BiomedicalDocument


def create_document() -> BiomedicalDocument:
    """Create a representative biomedical document."""

    return BiomedicalDocument(
        document_id="pubmed:123456",
        title="A biomedical research article",
        abstract="A representative biomedical abstract.",
        source="PubMed",
        source_id="123456",
        published_date=date(2024, 1, 15),
    )


def test_ingest_and_save_pubmed_documents(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ingested documents should be persisted and returned."""

    documents = [create_document()]
    storage_path = tmp_path / "corpus.json"
    saved: dict[str, object] = {}

    async def fake_ingest(
        query: str,
        client: object,
    ) -> list[BiomedicalDocument]:
        assert query == "biomedical research"
        return documents

    def fake_save(
        received_documents: list[BiomedicalDocument],
        path: Path,
    ) -> None:
        saved["documents"] = received_documents
        saved["path"] = path

    monkeypatch.setattr(
        ingestion_service,
        "ingest_pubmed_documents",
        fake_ingest,
    )
    monkeypatch.setattr(
        ingestion_service,
        "save_biomedical_documents",
        fake_save,
    )

    result = asyncio.run(
        ingestion_service.ingest_and_save_pubmed_documents(
            query="biomedical research",
            client=object(),
            path=storage_path,
        )
    )

    assert result == documents
    assert saved["documents"] == documents
    assert saved["path"] == storage_path


def test_ingest_and_save_rejects_empty_pubmed_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty PubMed result must not create a corpus."""

    async def fake_ingest(
        query: str,
        client: object,
    ) -> list[BiomedicalDocument]:
        return []

    def fail_if_saved(
        documents: list[BiomedicalDocument],
        path: Path,
    ) -> None:
        pytest.fail("Empty documents must not be saved.")

    monkeypatch.setattr(
        ingestion_service,
        "ingest_pubmed_documents",
        fake_ingest,
    )
    monkeypatch.setattr(
        ingestion_service,
        "save_biomedical_documents",
        fail_if_saved,
    )

    with pytest.raises(ValueError, match="no documents"):
        asyncio.run(
            ingestion_service.ingest_and_save_pubmed_documents(
                query="biomedical research",
                client=object(),
                path=tmp_path / "corpus.json",
            )
        )
