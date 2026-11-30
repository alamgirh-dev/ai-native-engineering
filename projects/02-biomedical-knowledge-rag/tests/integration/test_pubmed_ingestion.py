import asyncio

import httpx
import pytest

from biomedical_rag.ingestion.service import ingest_pubmed_document

PUBMED_XML = """
<PubmedArticleSet>
    <PubmedArticle>
        <MedlineCitation>
            <PMID>98765432</PMID>
            <Article>
                <Journal>
                    <Title>Example Medical Journal</Title>
                </Journal>
                <ArticleTitle>Artificial Intelligence in Healthcare</ArticleTitle>
                <Abstract>
                    <AbstractText>
                        This study examines applications of artificial intelligence
                        in healthcare.
                    </AbstractText>
                </Abstract>
                <AuthorList>
                    <Author>
                        <ForeName>Jane</ForeName>
                        <LastName>Doe</LastName>
                    </Author>
                </AuthorList>
            </Article>
        </MedlineCitation>
    </PubmedArticle>
</PubmedArticleSet>
"""


def test_ingest_pubmed_document_end_to_end():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["db"] == "pubmed"
        assert request.url.params["id"] == "98765432"
        assert request.url.params["retmode"] == "xml"

        return httpx.Response(200, text=PUBMED_XML)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await ingest_pubmed_document("98765432", client)

    document = asyncio.run(run())

    assert document.document_id == "pubmed:98765432"
    assert document.source_id == "98765432"
    assert document.title == "Artificial Intelligence in Healthcare"
    assert document.source == "Example Medical Journal"
    assert document.authors == ["Jane Doe"]
    assert "artificial intelligence" in document.abstract.lower()
    assert str(document.url) == "https://pubmed.ncbi.nlm.nih.gov/98765432/"


def test_ingestion_propagates_pubmed_http_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="Service Unavailable")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(httpx.HTTPStatusError):
                await ingest_pubmed_document("98765432", client)

    asyncio.run(run())


def test_ingestion_propagates_xml_parsing_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<InvalidXml>")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(ValueError, match="Invalid PubMed XML"):
                await ingest_pubmed_document("98765432", client)

    asyncio.run(run())
