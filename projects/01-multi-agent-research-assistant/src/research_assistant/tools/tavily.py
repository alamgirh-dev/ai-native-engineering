from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, HttpUrl

from research_assistant.config.settings import get_required_env

TAVILY_SEARCH_URL = "https://api.tavily.com/search"


class TavilySearchResult(BaseModel):
    """A single result returned by Tavily Search."""

    model_config = ConfigDict(extra="ignore")

    title: str
    url: HttpUrl
    content: str
    score: float | None = None
    raw_content: str | None = None
    published_date: str | None = None


class TavilySearchResponse(BaseModel):
    """Validated Tavily Search API response."""

    model_config = ConfigDict(extra="ignore")

    query: str
    results: list[TavilySearchResult] = Field(default_factory=list)


class TavilySearchClient:
    """Async HTTP client for the Tavily Search API."""

    def __init__(
        self,
        api_key: str | None = None,
        timeout: float = 20.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = api_key or get_required_env("TAVILY_API_KEY")

        if not self.api_key:
            raise ValueError(
                "TAVILY_API_KEY is required to use Tavily Search."
            )

        if timeout <= 0:
            raise ValueError("Timeout must be greater than zero.")

        self.timeout = timeout
        self.http_client = http_client

    async def search(
        self,
        query: str,
        max_results: int = 5,
        search_depth: Literal["basic", "advanced"] = "basic",
    ) -> list[TavilySearchResult]:
        """Search the web and return validated results."""

        if not query.strip():
            raise ValueError("Search query must not be empty.")

        if not 1 <= max_results <= 20:
            raise ValueError("max_results must be between 1 and 20.")

        if search_depth not in ("basic", "advanced"):
            raise ValueError("Unsupported search depth.")

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "query": query.strip(),
            "max_results": max_results,
            "search_depth": search_depth,
            "topic": "general",
            "include_answer": False,
            "include_raw_content": False,
        }

        if self.http_client is not None:
            response = await self.http_client.post(
                TAVILY_SEARCH_URL,
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
        else:
            async with httpx.AsyncClient(
                timeout=self.timeout
            ) as client:
                response = await client.post(
                    TAVILY_SEARCH_URL,
                    headers=headers,
                    json=payload,
                )

        response.raise_for_status()

        search_response = TavilySearchResponse.model_validate(
            response.json()
        )

        return search_response.results
