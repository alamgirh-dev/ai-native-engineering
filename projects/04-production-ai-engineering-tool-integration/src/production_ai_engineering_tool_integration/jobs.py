import asyncio
import logging
import time
from typing import Any

import httpx
from arq.connections import RedisSettings
from arq.worker import Retry, func

from .crossref import CrossrefWork, search_works
from .ollama import OllamaAPIError, summarize_works
from .settings import get_settings

logger = logging.getLogger(__name__)

OLLAMA_MAX_ATTEMPTS = 2
OLLAMA_RETRY_DELAY_SECONDS = 0.5


async def _summarize_with_fallback(
    works: list[CrossrefWork],
) -> dict[str, Any]:
    started_at = time.perf_counter()

    for attempt in range(OLLAMA_MAX_ATTEMPTS):
        try:
            summary = await summarize_works(works)
            if not works:
                return {
                    **summary,
                    "summary_error": None,
                }

            return {
                **summary,
                "latency_ms": (time.perf_counter() - started_at) * 1000,
                "summary_error": None,
            }
        except (
            OllamaAPIError,
            httpx.TimeoutException,
            httpx.TransportError,
            httpx.HTTPStatusError,
        ) as error:
            retryable = isinstance(
                error,
                (httpx.TimeoutException, httpx.TransportError),
            )
            if isinstance(error, httpx.HTTPStatusError):
                retryable = error.response.status_code == 429 or error.response.status_code >= 500

            if retryable and attempt + 1 < OLLAMA_MAX_ATTEMPTS:
                await asyncio.sleep(OLLAMA_RETRY_DELAY_SECONDS)
                continue

            logger.warning(
                "Ollama summary unavailable after %d attempt(s): %s",
                attempt + 1,
                type(error).__name__,
            )
            return {
                "summary": None,
                "prompt_tokens": None,
                "completion_tokens": None,
                "latency_ms": (time.perf_counter() - started_at) * 1000,
                "summary_error": "Local summary unavailable.",
            }

    raise RuntimeError("Ollama retry loop ended unexpectedly")


async def search_crossref_job(
    ctx: dict[str, Any],
    query: str,
    user_id: str,
) -> dict[str, Any]:
    try:
        works = await search_works(
            query,
            user_id=user_id,
            redis_client=ctx["redis"],
        )
    except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as error:
        raise Retry(defer=2) from error

    summary_result = await _summarize_with_fallback(works)
    return {
        "works": works,
        **summary_result,
    }


class WorkerSettings:
    functions = [
        func(
            search_crossref_job,
            timeout=90,
            max_tries=2,
            keep_result=3600,
        )
    ]
    redis_settings = RedisSettings.from_dsn(get_settings().redis_url)
