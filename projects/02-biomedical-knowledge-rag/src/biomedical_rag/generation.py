import re
from collections import defaultdict
from collections.abc import Sequence

import httpx

from biomedical_rag.citation_validation import (
    CitationValidationError,
    validate_answer_citations,
)
from biomedical_rag.schemas.embedded_chunk import EmbeddedChunk

OLLAMA_GENERATE_URL = "http://localhost:11434/api/generate"
ANSWER_GENERATION_MODEL = "qwen2.5:3b"
MAX_CITATION_ATTEMPTS = 2

PMID_TRAILING_PUNCTUATION_PATTERN = re.compile(
    r"(?P<citations>(?:\s*\[PMID:\s*\d+\])+)(?P<punctuation>[.!?])"
)

INSUFFICIENT_EVIDENCE_RESPONSE = (
    "Insufficient evidence was retrieved to answer this question reliably."
)


async def generate_biomedical_answer(
    question: str,
    retrieved_chunks: Sequence[tuple[EmbeddedChunk, float]],
    client: httpx.AsyncClient,
    model: str = ANSWER_GENERATION_MODEL,
    max_context_chunks: int = 5,
    max_chunks_per_document: int = 2,
    max_chars_per_chunk: int = 2500,
    normalize_citation_punctuation: bool = False,
) -> str:
    """Generate a citation-grounded biomedical answer from retrieved evidence."""
    if not question.strip():
        raise ValueError("Question must not be empty.")

    if not model.strip():
        raise ValueError("Model name must not be empty.")

    if max_context_chunks < 1:
        raise ValueError("max_context_chunks must be at least 1.")

    if max_chunks_per_document < 1:
        raise ValueError("max_chunks_per_document must be at least 1.")

    if max_chars_per_chunk < 1:
        raise ValueError("max_chars_per_chunk must be at least 1.")

    if not retrieved_chunks:
        return INSUFFICIENT_EVIDENCE_RESPONSE

    document_counts: dict[str, int] = defaultdict(int)
    selected_chunks: list[EmbeddedChunk] = []
    seen_chunk_ids: set[str] = set()

    for embedded_chunk, _score in retrieved_chunks:
        chunk = embedded_chunk.chunk

        if chunk.chunk_id in seen_chunk_ids:
            continue

        if document_counts[chunk.source_id] >= max_chunks_per_document:
            continue

        selected_chunks.append(embedded_chunk)
        seen_chunk_ids.add(chunk.chunk_id)
        document_counts[chunk.source_id] += 1

        if len(selected_chunks) >= max_context_chunks:
            break

    if not selected_chunks:
        return INSUFFICIENT_EVIDENCE_RESPONSE

    evidence_sections: list[str] = []

    for index, embedded_chunk in enumerate(selected_chunks, start=1):
        chunk = embedded_chunk.chunk
        source_url = str(chunk.url) if chunk.url else "Not available"
        published_date = str(chunk.published_date) if chunk.published_date else "Not available"
        evidence_sections.append(
            f"[Evidence {index}]\n"
            f"PMID: {chunk.source_id}\n"
            f"Title: {chunk.title}\n"
            f"Publication date: {published_date}\n"
            f"Source URL: {source_url}\n"
            f"Content:\n{chunk.content[:max_chars_per_chunk]}"
        )

    evidence_context = "\n\n".join(evidence_sections)
    allowed_pmids = {chunk.chunk.source_id for chunk in selected_chunks}
    allowed_pmids_text = ", ".join(sorted(allowed_pmids))

    prompt = f"""
You are a cautious biomedical evidence synthesis assistant.

Your task is to answer the user's question using ONLY the supplied
retrieved evidence. Evidence accuracy is more important than producing
a positive or complete answer.

USER QUESTION:
{question.strip()}

RETRIEVED EVIDENCE:
{evidence_context}

STRICT EVIDENCE RULES:

1. Evaluate each evidence item independently. A source may support
   one claim but be irrelevant to another claim.

2. A study title, research objective, background statement, or
   description of clinical practice is NOT evidence of a treatment
   effect or clinical outcome.

3. Only report a study finding when that finding is explicitly
   described in the supplied content.

4. Never invent, estimate, calculate, complete, or reconstruct
   missing statistics, event rates, confidence intervals, p-values,
   sample sizes, or treatment effects.

5. Report a numerical result only when the exact numerical values
   are explicitly available in the supplied evidence.

6. Do not use a citation merely because its title contains words
   related to the question. The cited source must directly support
   the specific claim.

7. Do not combine findings from unrelated studies to construct
   a treatment-effect conclusion.

8. Clearly distinguish observational associations from causal
   effects. Do not describe an association as proof of causation.

9. Preserve the studied population and clinical context.
   Do not generalize findings from a specific subgroup to all
   patients with the same condition.

10. A study about anticoagulant prescribing patterns, treatment
    timing, or breakthrough strokes does not by itself establish
    whether anticoagulant therapy reduces stroke risk.

DIRECT COMPARATIVE EVIDENCE RULES:

- A direct comparison exists when the supplied study explicitly
  reports an intervention or exposure group, a comparator group,
  and a comparison of the relevant clinical outcome between them.

- When these elements are explicitly reported, recognize the
  comparison as direct evidence for the studied population.
  Report the observed results and exact statistics when available.

- Do not claim that no direct comparison exists when the evidence
  explicitly reports both groups and their comparative outcome.

- Distinguish an observed association from a causal treatment
  effect, particularly when the study is observational.

- Descriptive prescribing rates, treatment timing without a
  relevant comparator, and breakthrough-event rates alone are
  not direct comparisons of treatment effectiveness.

- Evidence supporting a specific subgroup must not be generalized
  to a broader population.

11. If no supplied study directly supports the answer, explicitly
    state that the retrieved evidence is insufficient.

12. If only a specific subgroup is supported by the evidence,
    restrict the conclusion to that subgroup and explicitly mention
    the limitation.

13. Every factual sentence must end with citation(s) that directly
    support that sentence.

    Place citations AFTER the sentence's final punctuation.
    Never place citations before the sentence or on separate
    citation-only lines.

    Each citation bracket must contain exactly ONE PMID.

    When multiple sources support a sentence, use separate
    adjacent citation brackets, for example:
    The studies report different findings. [PMID: 42299459] [PMID: 42907775]

    Never combine multiple PMIDs inside a single bracket.
    Never use a citation at the beginning of a section or paragraph
    as support for factual statements that follow.

    Headings alone do not require citations.

14. Use only these permitted PMIDs:
    {allowed_pmids_text}

15. Do not provide individualized diagnosis or treatment instructions.

ANSWER CONSISTENCY RULES:

- Do not give a positive conclusion and then contradict it by saying
  that the same conclusion cannot be determined.
- If evidence is insufficient, make that the clear conclusion.
- Do not cite irrelevant evidence to make an answer appear stronger.
- If evidence supports only a limited conclusion, state that
  conclusion without overstating certainty.

- When evidence comes from an observational study, do not state
  that a treatment "reduces", "prevents", or "protects against"
  an outcome as an established causal treatment effect.

  Use wording such as "was associated with a lower observed
  incidence" and explicitly state that causation is not established.

- When the question asks about a broad population but direct
  evidence supports only a specific subgroup, the final conclusion
  must state that evidence is insufficient for the broader population.

  A subgroup-specific association may be described separately,
  but must not be presented as the conclusion for the broader
  population.

RESPONSE FORMAT:

1. Direct answer.
2. Supporting evidence, if available.
3. Important limitations.

Keep the answer concise. If the evidence is insufficient,
say so directly instead of guessing.
""".strip()

    for attempt in range(MAX_CITATION_ATTEMPTS):
        response = await client.post(
            OLLAMA_GENERATE_URL,
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0},
            },
        )
        response.raise_for_status()

        payload = response.json()

        if not isinstance(payload, dict):
            raise TypeError("Invalid Ollama response payload.")

        answer = payload.get("response")

        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Ollama returned an empty answer.")

        answer = answer.strip()

        if normalize_citation_punctuation:
            answer = PMID_TRAILING_PUNCTUATION_PATTERN.sub(
                r"\g<punctuation>\g<citations>",
                answer,
            )

        try:
            validate_answer_citations(
                answer=answer,
                allowed_pmids=allowed_pmids,
            )
        except CitationValidationError as exc:
            if attempt == MAX_CITATION_ATTEMPTS - 1:
                raise

            prompt = (
                f"{prompt}\n\n"
                "RETRY REQUIRED:\n"
                f"Previous response validation error: {exc}\n"
                "Rewrite the answer using the same evidence. "
                "Every factual statement must end with citations, each in a "
                "separate bracket containing exactly one PMID. "
                "Place sentence-ending punctuation before each citation. "
                "For example: The study reports an association. [PMID: 12345678] "
                "For multiple sources, use separate citations such as "
                "[PMID: 42299459] [PMID: 42907775]. "
                "Never combine multiple PMIDs inside one bracket. "
                "Do not invent or modify PMIDs. "
                "Do not infer findings from titles. "
                "If evidence is insufficient, explicitly abstain."
            )
            continue
        return answer

    raise RuntimeError("Biomedical answer generation ended unexpectedly.")
