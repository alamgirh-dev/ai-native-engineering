"""Orchestrate PubMed retrieval and document parsing."""

from pathlib import Path

import httpx

from biomedical_rag.ingestion.pubmed import (
    fetch_pubmed_article_xml,
    search_pubmed_pmids,
)
from biomedical_rag.ingestion.storage import save_biomedical_documents
from biomedical_rag.parsing.pubmed_xml import parse_pubmed_article_xml
from biomedical_rag.schemas.document import BiomedicalDocument


async def ingest_pubmed_document(
    pmid: str,
    client: httpx.AsyncClient,
) -> BiomedicalDocument:
    """Retrieve and normalize one PubMed article."""

    xml_content = await fetch_pubmed_article_xml(pmid, client)

    return parse_pubmed_article_xml(xml_content)


async def ingest_pubmed_documents(
    query: str,
    client: httpx.AsyncClient,
) -> list[BiomedicalDocument]:
    """Search PubMed and ingest all matching articles."""

    pmids = await search_pubmed_pmids(query, client)

    documents = []

    for pmid in pmids:
        document = await ingest_pubmed_document(pmid, client)
        documents.append(document)

    return documents


async def ingest_and_save_pubmed_documents(
    query: str,
    client: httpx.AsyncClient,
    path: Path,
) -> list[BiomedicalDocument]:
    """Ingest PubMed documents and persist the resulting corpus."""

    documents = await ingest_pubmed_documents(query, client)

    if not documents:
        raise ValueError("PubMed search returned no documents.")

    save_biomedical_documents(documents, path)

    return documents
