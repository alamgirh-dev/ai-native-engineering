"""Rerank biomedical retrieval candidates using an Ollama language model."""

import json
import math

import httpx

from biomedical_rag.retrieval.query_rewriting import (
    OLLAMA_GENERATE_URL,
    QUERY_REWRITING_MODEL,
)
from biomedical_rag.schemas.embedded_chunk import EmbeddedChunk

LLAMA_CPP_RERANK_URL = "http://127.0.0.1:9931/v1/rerank"


def _build_reranking_response_schema(
    candidate_ids: list[str],
) -> dict[str, object]:
    """Build a response schema constrained to the supplied candidate IDs."""

    return {
        "type": "object",
        "properties": {
            "rankings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "chunk_id": {
                            "type": "string",
                            "enum": candidate_ids,
                        },
                        "relevance_score": {
                            "type": "number",
                            "enum": [round(index / 100, 2) for index in range(101)],
                        },
                    },
                    "required": ["chunk_id", "relevance_score"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["rankings"],
        "additionalProperties": False,
    }


class OllamaReranker:
    """Rerank biomedical chunks according to their relevance to a query."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        model: str = QUERY_REWRITING_MODEL,
    ) -> None:
        self.client = client
        self.model = model

    async def __call__(
        self,
        query: str,
        candidates: list[EmbeddedChunk],
    ) -> list[tuple[EmbeddedChunk, float]]:
        """Return candidates ordered by model-assigned relevance scores."""

        normalized_query = query.strip()

        if not normalized_query:
            raise ValueError("Query must not be empty.")

        if not candidates:
            return []

        candidate_data = [
            {
                "chunk_id": candidate.chunk.chunk_id,
                "title": candidate.chunk.title,
                "content": candidate.chunk.content,
            }
            for candidate in candidates
        ]

        prompt = (
            "You are a biomedical information retrieval reranker. "
            "Evaluate how relevant each candidate passage is to the user's query. "
            "Consider clinical concepts, population, intervention, condition, "
            "and outcomes. Do not reward keyword overlap alone. "
            "Assign each candidate a relevance_score between 0.0 and 1.0. "
            "Return every candidate exactly once, preserving its chunk_id. "
            "Sort rankings from highest to lowest relevance_score. "
            "Return only valid JSON using this exact structure: "
            '{"rankings":[{"chunk_id":"...","relevance_score":0.95}]}'
            "\n\n"
            f"Query: {normalized_query}\n\n"
            f"Candidates: {json.dumps(candidate_data, ensure_ascii=False)}"
        )

        response = await self.client.post(
            OLLAMA_GENERATE_URL,
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "format": _build_reranking_response_schema(
                    [candidate.chunk.chunk_id for candidate in candidates]
                ),
                "options": {"temperature": 0},
            },
        )
        response.raise_for_status()

        payload = response.json()

        if not isinstance(payload, dict):
            raise TypeError("Ollama returned an invalid response.")

        model_output = payload.get("response")

        if not isinstance(model_output, str) or not model_output.strip():
            raise ValueError("Ollama returned an empty response.")

        try:
            ranking_data = json.loads(model_output)
        except json.JSONDecodeError as exc:
            raise ValueError("Ollama returned invalid ranking JSON.") from exc

        if not isinstance(ranking_data, dict):
            raise TypeError("Ollama returned an invalid ranking structure.")

        rankings = ranking_data.get("rankings")

        if not isinstance(rankings, list):
            raise TypeError(
                "Ollama response must contain a rankings list. "
                f"Raw model response: {model_output!r}"
            )
        candidates_by_id = {candidate.chunk.chunk_id: candidate for candidate in candidates}

        results: list[tuple[EmbeddedChunk, float]] = []
        seen_chunk_ids: set[str] = set()

        for ranking in rankings:
            if not isinstance(ranking, dict):
                raise TypeError("Ollama response must contain a rankings list.")

            chunk_id = ranking.get("chunk_id")
            score = ranking.get("relevance_score")

            if not isinstance(chunk_id, str) or chunk_id not in candidates_by_id:
                raise ValueError("Ollama returned an unknown chunk ID.")

            if chunk_id in seen_chunk_ids:
                raise ValueError("Ollama returned a duplicate chunk ID.")

            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not 0.0 <= score <= 1.0
            ):
                raise ValueError(
                    f"Relevance score for chunk {chunk_id!r} must be a number "
                    f"between 0.0 and 1.0; received {score!r} "
                    f"({type(score).__name__})."
                )

            seen_chunk_ids.add(chunk_id)
            results.append((candidates_by_id[chunk_id], float(score)))

        if seen_chunk_ids != set(candidates_by_id):
            raise ValueError("Ollama did not return every candidate.")

        return sorted(results, key=lambda item: item[1], reverse=True)


class LlamaCppReranker:
    """Rerank biomedical chunks using a local llama.cpp reranking server."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        url: str = LLAMA_CPP_RERANK_URL,
    ) -> None:
        self.client = client
        self.url = url

    async def __call__(
        self,
        query: str,
        candidates: list[EmbeddedChunk],
    ) -> list[tuple[EmbeddedChunk, float]]:
        """Return candidates ordered by llama.cpp relevance scores."""

        normalized_query = query.strip()

        if not normalized_query:
            raise ValueError("Query must not be empty.")

        if not candidates:
            return []

        documents = [
            f"Title: {candidate.chunk.title}\n\nContent: {candidate.chunk.content}"
            for candidate in candidates
        ]

        response = await self.client.post(
            self.url,
            json={
                "query": normalized_query,
                "documents": documents,
                "top_n": len(candidates),
            },
        )
        response.raise_for_status()

        payload = response.json()

        if not isinstance(payload, dict):
            raise TypeError("llama.cpp returned an invalid response.")

        rankings = payload.get("results")

        if not isinstance(rankings, list):
            raise TypeError("llama.cpp response must contain a results list.")

        results: list[tuple[EmbeddedChunk, float]] = []
        seen_indices: set[int] = set()

        for ranking in rankings:
            if not isinstance(ranking, dict):
                raise TypeError("llama.cpp returned an invalid ranking item.")
            index = ranking.get("index")
            score = ranking.get("relevance_score")

            if isinstance(index, bool) or not isinstance(index, int):
                raise TypeError(f"Invalid reranker document index: {index!r}")
            if index < 0 or index >= len(candidates):
                raise ValueError(f"Unknown reranker document index: {index!r}")

            if index in seen_indices:
                raise ValueError(f"llama.cpp returned a duplicate document index: {index}")

            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(score)
                or not 0.0 <= score <= 1.0
            ):
                raise ValueError(
                    f"Invalid relevance score for document index {index}: "
                    f"{score!r}. Expected a finite number between 0.0 and 1.0."
                )

            seen_indices.add(index)
            results.append((candidates[index], float(score)))

        if len(seen_indices) != len(candidates):
            raise ValueError("llama.cpp did not return every candidate.")

        return sorted(
            results,
            key=lambda item: item[1],
            reverse=True,
        )
