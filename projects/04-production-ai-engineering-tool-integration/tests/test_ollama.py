import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from production_ai_engineering_tool_integration import ollama


def test_summarize_works_calls_configured_local_model(monkeypatch) -> None:
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        ollama,
        "get_settings",
        lambda: SimpleNamespace(
            ollama_base_url="http://127.0.0.1:11434/",
            ollama_model="qwen3.5:2b-q4_K_M",
        ),
    )

    async def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "message": {"content": "The records cover AI engineering."},
                "prompt_eval_count": 120,
                "eval_count": 9,
            },
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await ollama.summarize_works(
                [
                    {
                        "doi": "10.1234/example",
                        "title": "AI Engineering",
                        "authors": ["A. Author"],
                        "year": 2025,
                        "url": "https://doi.org/10.1234/example",
                    }
                ],
                client=client,
            )

    result = asyncio.run(run())

    assert captured["url"] == "http://127.0.0.1:11434/api/chat"
    body = captured["body"]
    assert isinstance(body, dict)
    assert body["model"] == "qwen3.5:2b-q4_K_M"
    assert result["summary"] == "The records cover AI engineering."
    assert result["prompt_tokens"] == 120
    assert result["completion_tokens"] == 9
    assert result["latency_ms"] >= 0


def test_summarize_works_rejects_invalid_response(monkeypatch) -> None:
    monkeypatch.setattr(
        ollama,
        "get_settings",
        lambda: SimpleNamespace(
            ollama_base_url="http://127.0.0.1:11434",
            ollama_model="qwen3.5:2b-q4_K_M",
        ),
    )

    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": ""}})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await ollama.summarize_works(
                [
                    {
                        "doi": None,
                        "title": "AI Engineering",
                        "authors": [],
                        "year": None,
                        "url": None,
                    }
                ],
                client=client,
            )

    with pytest.raises(ollama.OllamaAPIError):
        asyncio.run(run())


def test_summarize_empty_results_skips_ollama() -> None:
    calls = 0

    async def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(500)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await ollama.summarize_works([], client=client)

    result = asyncio.run(run())

    assert calls == 0
    assert result["prompt_tokens"] == 0
    assert result["completion_tokens"] == 0
    assert result["summary"] == "No matching papers were returned."
