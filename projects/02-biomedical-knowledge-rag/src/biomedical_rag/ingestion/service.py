"""Orchestrate PubMed retrieval and document parsing."""

import httpx

from biomedical_rag.ingestion.pubmed import fetch_pubmed_article_xml
from biomedical_rag.parsing.pubmed_xml import parse_pubmed_article_xml
from biomedical_rag.schemas.document import BiomedicalDocument


async def ingest_pubmed_document(
    pmid: str,
    client: httpx.AsyncClient,
) -> BiomedicalDocument:
    """Retrieve and normalize one PubMed article."""

    xml_content = await fetch_pubmed_article_xml(pmid, client)

    return parse_pubmed_article_xml(xml_content)
