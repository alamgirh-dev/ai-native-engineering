"""Biomedical literature query planning agent."""

import os

from backend.ollama_client import generate

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://127.0.0.1:11434",
)
GENERATION_MODEL = "granite3.3:2b"
GENERATION_TIMEOUT_SECONDS = 120


def plan_research_question(question: str) -> str:
    """Break a biomedical research question into focused search subtasks."""

    if not question.strip():
        raise ValueError("Research question must not be empty.")

    prompt = (
        "You are a biomedical literature query planner.\n\n"
        "Break the research question into focused, non-overlapping "
        "literature-search subtasks.\n"
        "Return a numbered list of subtasks only.\n"
        "Do not answer the research question.\n"
        "Keep every subtask neutral. Do not assume an association, "
        "direction, causality, or outcome that is not established "
        "by the research question.\n\n"
        f"Research question: {question.strip()}"
    )

    return generate(
        prompt,
        base_url=OLLAMA_BASE_URL,
        model=GENERATION_MODEL,
        timeout_seconds=GENERATION_TIMEOUT_SECONDS,
    )
