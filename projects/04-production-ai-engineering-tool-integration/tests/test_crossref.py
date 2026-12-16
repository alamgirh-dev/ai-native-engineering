import asyncio

import httpx
import pytest
from redis.exceptions import RedisError

from production_ai_engineering_tool_integration.crossref import (
    CrossrefAPIError,
    CrossrefRateLimitError,
    search_works,
)


class FakeRedis:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.counters: dict[str, int] = {}
        self.expiration_seconds: dict[str, int] = {}

    async def incr(self, key: str) -> int:
        self.counters[key] = self.counters.get(key, 0) + 1
        return self.counters[key]

    async def expire(self, key: str, seconds: int) -> bool:
        self.expiration_seconds[key] = seconds
        return True

    async def get(self, key: str) -> str | None:
        return self.values.get(key)

    async def set(self, key: str, value: str, *, ex: int) -> bool:
        self.values[key] = value
        self.expiration_seconds[key] = ex
        return True


def test_search_works_parses_metadata_without_network() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["query.bibliographic"] == "AI engineering"
        assert request.url.params["rows"] == "3"
        assert request.headers["User-Agent"] == "Phase4ResearchPlatform/0.1.0"
        return httpx.Response(
            200,
            json={
                "message": {
                    "items": [
                        {
                            "DOI": "10.1234/example",
                            "title": ["AI Engineering"],
                            "author": [{"given": "Jane", "family": "Doe"}],
                            "published-print": {"date-parts": [[2024, 2, 1]]},
                            "URL": "https://doi.org/10.1234/example",
                        },
                        {"title": []},
                    ]
                }
            },
        )

    async def invoke():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await search_works("AI engineering", limit=3, client=client)

    result = asyncio.run(invoke())

    assert result == [
        {
            "doi": "10.1234/example",
            "title": "AI Engineering",
            "authors": ["Jane Doe"],
            "year": 2024,
            "url": "https://doi.org/10.1234/example",
        }
    ]


def test_search_works_retries_server_error() -> None:
    attempts = 0

    async def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503)
        return httpx.Response(200, json={"message": {"items": []}})

    async def invoke():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await search_works("AI engineering", client=client)

    assert asyncio.run(invoke()) == []
    assert attempts == 2


@pytest.mark.parametrize(
    ("query", "limit"),
    [(" ", 5), ("x" * 201, 5), ("valid", 0), ("valid", 11)],
)
def test_search_works_rejects_invalid_input(query: str, limit: int) -> None:
    with pytest.raises(ValueError):
        asyncio.run(search_works(query, limit=limit))


def test_search_works_caches_result_for_15_minutes() -> None:
    attempts = 0

    async def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            200,
            json={"message": {"items": [{"title": ["Cached result"]}]}},
        )

    async def invoke():
        cache = FakeRedis()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            first = await search_works(
                "AI engineering",
                client=client,
                user_id="user-1",
                redis_client=cache,
            )
            second = await search_works(
                "AI engineering",
                client=client,
                user_id="user-1",
                redis_client=cache,
            )
        return first, second, cache

    first, second, cache = asyncio.run(invoke())

    assert first == second
    assert attempts == 1
    assert any(
        key.startswith("phase4:crossref:cache:") and seconds == 900
        for key, seconds in cache.expiration_seconds.items()
    )


def test_search_works_enforces_per_user_rate_limit() -> None:
    async def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"message": {"items": [{"title": ["Cached result"]}]}},
        )

    async def invoke() -> None:
        cache = FakeRedis()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            for _ in range(10):
                await search_works(
                    "AI engineering",
                    client=client,
                    user_id="user-1",
                    redis_client=cache,
                )

            with pytest.raises(CrossrefRateLimitError):
                await search_works(
                    "AI engineering",
                    client=client,
                    user_id="user-1",
                    redis_client=cache,
                )

    asyncio.run(invoke())


def test_search_works_fails_closed_when_redis_is_unavailable() -> None:
    class BrokenRedis:
        async def incr(self, key: str) -> int:
            raise RedisError("simulated Redis outage")

    async def invoke() -> None:
        async with httpx.AsyncClient() as client:
            await search_works(
                "AI engineering",
                client=client,
                user_id="user-1",
                redis_client=BrokenRedis(),
            )

    with pytest.raises(CrossrefAPIError, match="rate limiter unavailable"):
        asyncio.run(invoke())
