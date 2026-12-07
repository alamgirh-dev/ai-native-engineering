"""Tests for biomedical query rewriting with Ollama."""

import asyncio
import json

import httpx
import pytest

from biomedical_rag.retrieval.query_rewriting import rewrite_biomedical_query


def test_rewrite_biomedical_query_sends_prompt_and_returns_query() -> None:
    query = (
        "In elderly patients with atrial fibrillation, "
        "does anticoagulant therapy reduce the risk of ischemic stroke?"
    )
    expected_query = "Aged[MeSH Terms] AND Atrial Fibrillation[MeSH Terms] AND Anticoagulants[MeSH Terms] AND Stroke[MeSH Terms]"
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        payload = json.loads(request.content)
        captured["payload"] = payload

        return httpx.Response(
            200,
            json={"response": f"  {expected_query}  ", "done": True},
        )

    async def run() -> str:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            base_url="http://ollama.test",
        ) as client:
            return await rewrite_biomedical_query(query, client)

    result = asyncio.run(run())

    assert result == expected_query
    assert captured["path"] == "/api/generate"

    payload = captured["payload"]
    assert isinstance(payload, dict)
    assert payload["model"] == "qwen3.5:4b-q4_K_M"
    assert payload["stream"] is False
    assert payload["options"] == {"temperature": 0}
    assert payload["think"] is False

    prompt = payload["prompt"]
    assert query in prompt
    assert "Preserve every original clinical concept" in prompt
    assert "Return only the query" in prompt
    assert "Do not use /exp" in prompt
    assert "Do not quote MeSH terms" in prompt


def test_rewrite_biomedical_query_rejects_empty_query() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        pytest.fail("Ollama must not be called for an empty query.")

    async def run() -> None:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            base_url="http://ollama.test",
        ) as client:
            with pytest.raises(ValueError, match="Query must not be empty"):
                await rewrite_biomedical_query("   ", client)

    asyncio.run(run())


def test_rewrite_biomedical_query_rejects_empty_model_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"response": "   ", "done": True})

    async def run() -> None:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            base_url="http://ollama.test",
        ) as client:
            with pytest.raises(ValueError, match="Ollama returned an empty response"):
                await rewrite_biomedical_query(
                    "metformin and type 2 diabetes",
                    client,
                )

    asyncio.run(run())


def test_rewrite_biomedical_query_propagates_http_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="Internal Server Error")

    async def run() -> None:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            base_url="http://ollama.test",
        ) as client:
            with pytest.raises(httpx.HTTPStatusError):
                await rewrite_biomedical_query(
                    "metformin and type 2 diabetes",
                    client,
                )

    asyncio.run(run())


def test_normalizes_model_generated_mesh_explosion_syntax() -> None:
    model_query = '("Elderly"[MeSH Terms] OR "Elderly"/exp) AND "Alzheimer Disease"/exp'
    expected_query = (
        "(Elderly[MeSH Terms] OR Elderly[MeSH Terms]) AND Alzheimer Disease[MeSH Terms]"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"response": model_query},
        )

    async def run() -> str:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            base_url="http://ollama.test",
        ) as client:
            return await rewrite_biomedical_query(
                "elderly patients with Alzheimer's disease",
                client,
            )

    result = asyncio.run(run())

    assert result == expected_query
    assert "/exp" not in result.lower()
    assert '"Elderly"[MeSH Terms]' not in result


def test_normalizes_anticoagulation_to_official_mesh_descriptor() -> None:
    model_query = "Anticoagulation[MeSH Terms]"
    expected_query = "Anticoagulants[MeSH Terms]"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"response": model_query},
        )

    async def run() -> str:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            base_url="http://ollama.test",
        ) as client:
            return await rewrite_biomedical_query(
                "anticoagulation",
                client,
            )

    result = asyncio.run(run())

    assert result == expected_query
