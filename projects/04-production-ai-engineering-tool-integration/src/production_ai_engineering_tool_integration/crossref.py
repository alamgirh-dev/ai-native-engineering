import hashlib
import json
import time
from typing import TypedDict

import httpx
from redis.asyncio import Redis
from redis.exceptions import RedisError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from .settings import get_settings

CROSSREF_WORKS_URL = "https://api.crossref.org/works"
USER_AGENT = "Phase4ResearchPlatform/0.1.0"
RATE_LIMIT_PER_MINUTE = 10
RATE_LIMIT_WINDOW_SECONDS = 60
CACHE_TTL_SECONDS = 900


class CrossrefWork(TypedDict):
    doi: str | None
    title: str
    authors: list[str]
    year: int | None
    url: str | None


class CrossrefAPIError(Exception):
    pass


class CrossrefRateLimitError(CrossrefAPIError):
    pass


def _is_retryable(error: BaseException) -> bool:
    if isinstance(error, (httpx.TimeoutException, httpx.TransportError)):
        return True
    return isinstance(error, httpx.HTTPStatusError) and (
        error.response.status_code == 429 or error.response.status_code >= 500
    )


def _parse_work(item: object) -> CrossrefWork | None:
    if not isinstance(item, dict):
        return None

    raw_titles = item.get("title")
    title = (
        raw_titles[0]
        if isinstance(raw_titles, list) and raw_titles and isinstance(raw_titles[0], str)
        else ""
    )
    if not title:
        return None

    authors: list[str] = []
    raw_authors = item.get("author")
    if isinstance(raw_authors, list):
        for author in raw_authors:
            if isinstance(author, dict):
                name = " ".join(
                    value
                    for value in (author.get("given"), author.get("family"))
                    if isinstance(value, str) and value
                )
                if name:
                    authors.append(name)

    year = None
    for date_field in ("published-print", "published-online", "published"):
        published = item.get(date_field)
        if isinstance(published, dict):
            date_parts = published.get("date-parts")
            if (
                isinstance(date_parts, list)
                and date_parts
                and isinstance(date_parts[0], list)
                and date_parts[0]
                and isinstance(date_parts[0][0], int)
            ):
                year = date_parts[0][0]
                break

    doi = item.get("DOI")
    url = item.get("URL")
    return {
        "doi": doi if isinstance(doi, str) else None,
        "title": title,
        "authors": authors,
        "year": year,
        "url": url if isinstance(url, str) else None,
    }


@retry(
    retry=retry_if_exception(_is_retryable),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.25, min=0.25, max=2),
    reraise=True,
)
async def _request_works(
    client: httpx.AsyncClient,
    query: str,
    limit: int,
) -> list[CrossrefWork]:
    response = await client.get(
        CROSSREF_WORKS_URL,
        params={"query.bibliographic": query, "rows": limit},
        headers={"User-Agent": USER_AGENT},
    )
    response.raise_for_status()

    payload = response.json()
    message = payload.get("message") if isinstance(payload, dict) else None
    items = message.get("items") if isinstance(message, dict) else None
    if not isinstance(items, list):
        raise CrossrefAPIError("Invalid response from Crossref")

    return [work for item in items if (work := _parse_work(item)) is not None]


async def search_works(
    query: str,
    *,
    limit: int = 5,
    client: httpx.AsyncClient | None = None,
    user_id: str | None = None,
    redis_client: Redis | None = None,
) -> list[CrossrefWork]:
    query = query.strip()
    if not query or len(query) > 200:
        raise ValueError("query must contain 1 to 200 characters")
    if not 1 <= limit <= 10:
        raise ValueError("limit must be between 1 and 10")
    if user_id is not None and not user_id.strip():
        raise ValueError("user_id must not be empty")
    if user_id is None and redis_client is not None:
        raise ValueError("user_id is required when using Redis")

    async def fetch_works() -> list[CrossrefWork]:
        if client is not None:
            return await _request_works(client, query, limit)

        timeout = httpx.Timeout(5.0, connect=2.0)
        async with httpx.AsyncClient(timeout=timeout) as request_client:
            return await _request_works(request_client, query, limit)

    if user_id is None:
        return await fetch_works()

    owns_redis_client = redis_client is None
    active_redis_client = redis_client or Redis.from_url(
        get_settings().redis_url,
        decode_responses=True,
    )
    rate_window = int(time.time() // RATE_LIMIT_WINDOW_SECONDS)
    rate_key = f"phase4:crossref:rate:{user_id}:{rate_window}"
    cache_digest = hashlib.sha256(f"{query.casefold()}\0{limit}".encode("utf-8")).hexdigest()
    cache_key = f"phase4:crossref:cache:v1:{cache_digest}"

    try:
        request_count = await active_redis_client.incr(rate_key)
        if request_count == 1:
            await active_redis_client.expire(rate_key, RATE_LIMIT_WINDOW_SECONDS)
        if request_count > RATE_LIMIT_PER_MINUTE:
            raise CrossrefRateLimitError("Crossref search rate limit exceeded")

        cached = await active_redis_client.get(cache_key)
        if cached is not None:
            if isinstance(cached, bytes):
                cached = cached.decode("utf-8")
            cached_results = json.loads(cached)
            if not isinstance(cached_results, list) or not all(
                isinstance(item, dict) for item in cached_results
            ):
                raise CrossrefAPIError("Invalid cached Crossref response")
            return cached_results

        results = await fetch_works()
        await active_redis_client.set(
            cache_key,
            json.dumps(results),
            ex=CACHE_TTL_SECONDS,
        )
        return results
    except RedisError as error:
        raise CrossrefAPIError("Crossref cache or rate limiter unavailable") from error
    finally:
        if owns_redis_client:
            await active_redis_client.aclose()
