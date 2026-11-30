import asyncio

import httpx
import pytest

from biomedical_rag.ingestion.pubmed import fetch_pubmed_article_xml


def test_fetch_pubmed_article_xml():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["db"] == "pubmed"
        assert request.url.params["id"] == "12345678"
        assert request.url.params["retmode"] == "xml"

        return httpx.Response(200, text="<PubmedArticleSet></PubmedArticleSet>")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await fetch_pubmed_article_xml("12345678", client)

    result = asyncio.run(run())

    assert result == "<PubmedArticleSet></PubmedArticleSet>"


@pytest.mark.parametrize("pmid", ["", "   ", "abc", "123abc", "-123"])
def test_fetch_rejects_invalid_pmid(pmid: str):
    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, text="unexpected"))
        ) as client:
            with pytest.raises(ValueError, match="PMID must contain only numeric characters"):
                await fetch_pubmed_article_xml(pmid, client)

    asyncio.run(run())


def test_fetch_strips_pmid_whitespace():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["id"] == "12345678"
        return httpx.Response(200, text="<article />")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await fetch_pubmed_article_xml(" 12345678 ", client)

    assert asyncio.run(run()) == "<article />"


def test_fetch_propagates_http_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="Internal Server Error")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(httpx.HTTPStatusError):
                await fetch_pubmed_article_xml("12345678", client)

    asyncio.run(run())


def test_fetch_rejects_empty_response():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="   ")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(ValueError, match="PubMed returned an empty response"):
                await fetch_pubmed_article_xml("12345678", client)

    asyncio.run(run())
