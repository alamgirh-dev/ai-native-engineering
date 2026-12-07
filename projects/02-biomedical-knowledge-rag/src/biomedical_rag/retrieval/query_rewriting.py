"""Rewrite biomedical questions into PubMed Boolean search queries."""

import re

import httpx

OLLAMA_GENERATE_URL = "http://localhost:11434/api/generate"
QUERY_REWRITING_MODEL = "qwen3.5:4b-q4_K_M"
PUBMED_MESH_EXPLOSION_PATTERN = re.compile(
    r'"([^"]+)"/exp\b',
    re.IGNORECASE,
)

PUBMED_QUOTED_MESH_PATTERN = re.compile(
    r'"([^"]+)"\s*(?=\[MeSH Terms\])',
    re.IGNORECASE,
)
PUBMED_ANTICOAGULATION_MESH_ALIAS_PATTERN = re.compile(
    r"\bAnticoagulation(?=\[MeSH Terms\])",
    re.IGNORECASE,
)


async def rewrite_biomedical_query(
    query: str,
    client: httpx.AsyncClient,
) -> str:
    """Rewrite a biomedical question into a concise PubMed Boolean query."""

    normalized_query = query.strip()

    if not normalized_query:
        raise ValueError("Query must not be empty.")

    prompt = (
        "Convert the clinical question into a concise PubMed Boolean search query. "
        "Use AND between distinct clinical concepts and OR between clinically "
        "appropriate synonyms. Preserve every original clinical concept, including "
        "the population, intervention, condition, and outcome. Preserve age groups "
        "and other clinically important constraints. Do not invent concepts, omit "
        "original concepts, or add unnecessary Title/Abstract field restrictions. "
        "Use valid NCBI PubMed search syntax. "
        "Use official MeSH descriptor names when known, followed by the "
        "For anticoagulation therapy, use the official MeSH descriptor "
        "Anticoagulants rather than Anticoagulation. "
        "unquoted [MeSH Terms] field tag. "
        "Do not quote MeSH terms when using the [MeSH Terms] field tag. "
        "Do not use /exp syntax or any unsupported field syntax. "
        "PubMed automatically explodes MeSH terms by default. "
        "Use [mh:noexp] only when explicitly required. "
        "Use [Title/Abstract] for appropriate free-text terms. "
        "Do not place MeSH field tags on ordinary free-text phrases. "
        "Return only the query, without explanations.\n\n"
        f"Clinical question: {normalized_query}\n\n"
        "PubMed query:"
    )

    response = await client.post(
        OLLAMA_GENERATE_URL,
        json={
            "model": QUERY_REWRITING_MODEL,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {"temperature": 0},
        },
    )
    response.raise_for_status()

    payload = response.json()

    if not isinstance(payload, dict):
        raise TypeError("Ollama returned an invalid response.")

    rewritten_query = payload.get("response")

    if not isinstance(rewritten_query, str) or not rewritten_query.strip():
        raise ValueError("Ollama returned an empty response.")

    rewritten_query = rewritten_query.strip()

    rewritten_query = PUBMED_MESH_EXPLOSION_PATTERN.sub(
        lambda match: f"{match.group(1)}[MeSH Terms]",
        rewritten_query,
    )

    rewritten_query = PUBMED_QUOTED_MESH_PATTERN.sub(
        r"\1",
        rewritten_query,
    )

    rewritten_query = PUBMED_ANTICOAGULATION_MESH_ALIAS_PATTERN.sub(
        "Anticoagulants",
        rewritten_query,
    )
    return rewritten_query

    return rewritten_query
