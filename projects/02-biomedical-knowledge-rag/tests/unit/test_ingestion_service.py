import asyncio

import httpx
import pytest

from biomedical_rag.ingestion import service
from biomedical_rag.ingestion.service import ingest_pubmed_documents


def test_ingest_pubmed_documents():
    first_document = object()
    second_document = object()
    calls = []

    async def fake_search(query: str, client: httpx.AsyncClient) -> list[str]:
        calls.append(("search", query))
        return ["12345678", "87654321"]

    async def fake_ingest(
        pmid: str,
        client: httpx.AsyncClient,
    ) -> object:
        calls.append(("ingest", pmid))
        return {
            "12345678": first_document,
            "87654321": second_document,
        }[pmid]

    async def run():
        async with httpx.AsyncClient() as client:
            return await ingest_pubmed_documents(
                "artificial intelligence healthcare",
                client,
            )

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(service, "search_pubmed_pmids", fake_search)
    monkeypatch.setattr(service, "ingest_pubmed_document", fake_ingest)

    try:
        result = asyncio.run(run())
    finally:
        monkeypatch.undo()

    assert result == [first_document, second_document]
    assert calls == [
        ("search", "artificial intelligence healthcare"),
        ("ingest", "12345678"),
        ("ingest", "87654321"),
    ]


def test_ingest_pubmed_documents_returns_empty_list_when_no_results(
    monkeypatch: pytest.MonkeyPatch,
):
    async def fake_search(query: str, client: httpx.AsyncClient) -> list[str]:
        return []

    async def unexpected_ingest(
        pmid: str,
        client: httpx.AsyncClient,
    ) -> object:
        pytest.fail("Ingestion should not run when no PMID is found")

    monkeypatch.setattr(service, "search_pubmed_pmids", fake_search)
    monkeypatch.setattr(service, "ingest_pubmed_document", unexpected_ingest)

    async def run():
        async with httpx.AsyncClient() as client:
            return await ingest_pubmed_documents("unknown topic", client)

    assert asyncio.run(run()) == []


def test_ingest_pubmed_documents_propagates_ingestion_error(
    monkeypatch: pytest.MonkeyPatch,
):
    async def fake_search(query: str, client: httpx.AsyncClient) -> list[str]:
        return ["12345678"]

    async def failing_ingest(
        pmid: str,
        client: httpx.AsyncClient,
    ) -> object:
        raise ValueError("Document parsing failed")

    monkeypatch.setattr(service, "search_pubmed_pmids", fake_search)
    monkeypatch.setattr(service, "ingest_pubmed_document", failing_ingest)

    async def run():
        async with httpx.AsyncClient() as client:
            return await ingest_pubmed_documents("diabetes", client)

    with pytest.raises(ValueError, match="Document parsing failed"):
        asyncio.run(run())
