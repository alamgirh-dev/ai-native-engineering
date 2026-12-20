"""Biomedical evidence analysis agent."""

import os

from backend.ollama_client import generate

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://127.0.0.1:11434",
)
GENERATION_MODEL = "granite3.3:2b"
GENERATION_TIMEOUT_SECONDS = 120


def analyze_evidence(
    research_question: str,
    retrieved_evidence: str,
) -> str:
    """Analyze retrieved biomedical evidence without inventing findings."""

    if not research_question.strip():
        raise ValueError("Research question must not be empty.")

    if not retrieved_evidence.strip():
        raise ValueError("Retrieved evidence must not be empty.")

    prompt = (
        "You are a biomedical Evidence Analysis Agent.\n\n"
        "STRICT SOURCE-ONLY ANALYSIS:\n"
        "- Treat the supplied evidence as the only source of facts.\n"
        "- Do not use prior knowledge or general biomedical knowledge.\n"
        "- Report only findings explicitly stated in the evidence.\n"
        "- Do not infer study population, sample size, methodology, "
        "measurement methods, statistical results, or outcomes.\n"
        "- Do not assume self-reported data, selection bias, confounding, "
        "or other methodological limitations unless explicitly stated.\n"
        "- Do not infer positive or negative association directions.\n"
        "- Do not infer causality.\n"
        "- Do not invent supporting or contradictory findings.\n"
        "- Preserve source identifiers exactly as supplied.\n"
        "- Never fabricate citations or statistics.\n"
        "- For every missing detail, state only: "
        "'Not specified in the supplied evidence.'\n"
        "- Do not add hypothetical limitations or possible explanations.\n"
        "- Do not provide clinical diagnosis or treatment instructions.\n\n"
        "Return exactly these sections:\n"
        "1. Explicitly Reported Findings\n"
        "2. Supporting Evidence\n"
        "3. Contradictory Evidence\n"
        "4. Explicitly Reported Limitations\n"
        "5. Missing Information\n\n"
        "If a section has no explicitly supported information, "
        "state that it is not specified in the supplied evidence.\n\n"
        f"Research question:\n{research_question.strip()}\n\n"
        f"Retrieved evidence:\n{retrieved_evidence.strip()}\n\n"
        "Produce concise analysis without adding information "
        "beyond the supplied evidence."
    )

    return generate(
        prompt,
        base_url=OLLAMA_BASE_URL,
        model=GENERATION_MODEL,
        timeout_seconds=GENERATION_TIMEOUT_SECONDS,
    )
