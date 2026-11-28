
import asyncio
import json

import httpx
import pytest

from research_assistant.tools.tavily import TavilySearchClient


def test_tavily_search_returns_validated_results():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.headers["Authorization"] == "Bearer test-api-key"

        payload = json.loads(request.content)
        assert payload["query"] == "LangGraph architecture"
        assert payload["max_results"] == 3
        assert payload["search_depth"] == "basic"

        return httpx.Response(
            200,
            json={
                "query": "LangGraph architecture",
                "results": [
                    {
                        "title": "LangGraph Documentation",
                        "url": "https://docs.langchain.com/oss/python/langgraph/overview",
                        "content": "LangGraph is a framework for building stateful agents.",
                        "score": 0.95,
                    }
                ],
            },
        )

    async def run_test():
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(transport=transport) as http_client:
            client = TavilySearchClient(
                api_key="test-api-key",
                http_client=http_client,
            )

            results = await client.search(
                query="LangGraph architecture",
                max_results=3,
            )

            assert len(results) == 1
            assert results[0].title == "LangGraph Documentation"
            assert results[0].score == 0.95
            assert "stateful agents" in results[0].content

    asyncio.run(run_test())


def test_tavily_search_rejects_empty_query():
    client = TavilySearchClient(api_key="test-api-key")

    with pytest.raises(ValueError, match="Search query must not be empty"):
        asyncio.run(client.search("   "))


def test_tavily_search_rejects_invalid_max_results():
    client = TavilySearchClient(api_key="test-api-key")

    with pytest.raises(ValueError, match="max_results must be between 1 and 20"):
        asyncio.run(client.search("LangGraph", max_results=21))


def test_tavily_search_raises_for_http_errors():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"detail": "Unauthorized"})

    async def run_test():
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(transport=transport) as http_client:
            client = TavilySearchClient(
                api_key="test-api-key",
                http_client=http_client,
            )

            with pytest.raises(httpx.HTTPStatusError):
                await client.search("LangGraph")

    asyncio.run(run_test())
