"""Biomedical evidence fact-checking and validation agent."""

import json
import os
import re

from backend.agents.evidence_integrity import check_evidence_integrity
from backend.ollama_client import generate

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://127.0.0.1:11434",
)
GENERATION_MODEL = "granite3.3:2b"
GENERATION_TIMEOUT_SECONDS = 120

EXTRACTION_MODEL = "qwen2.5:1.5b"
VALIDATION_MODEL_CANDIDATE = "qwen2.5:3b"

_SENTENCE_BOUNDARY_PATTERN = re.compile(r"[.!?](?=\s|$)|\r?\n")


def _split_original_sentences(original_analysis: str) -> list[str]:
    """Split the original analysis while preserving sentence text."""

    sentences = []
    sentence_start = 0

    for boundary in _SENTENCE_BOUNDARY_PATTERN.finditer(original_analysis):
        sentence = original_analysis[sentence_start : boundary.end()].strip()

        if sentence:
            sentences.append(sentence)

        sentence_start = boundary.end()

    trailing_sentence = original_analysis[sentence_start:].strip()

    if trailing_sentence:
        sentences.append(trailing_sentence)

    return sentences


def _parse_extracted_claims(extraction_response: str) -> list[object]:
    """Parse claim lists returned as JSON arrays or claims objects."""

    if not isinstance(extraction_response, str) or not extraction_response.strip():
        raise ValueError("Claim extraction returned an empty response.")

    response_text = extraction_response.strip()

    # Some Ollama model responses wrap otherwise valid JSON in Markdown fences.
    if response_text.startswith("```"):
        lines = response_text.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            response_text = "\n".join(lines[1:-1]).strip()

    try:
        extracted_data = json.loads(response_text)
    except json.JSONDecodeError as exc:
        raise ValueError("Claim extraction returned invalid JSON.") from exc

    # Ollama's JSON-constrained output may use {"claims": [...]}.
    if isinstance(extracted_data, dict):
        if "claims" not in extracted_data:
            raise TypeError("Claim extraction object must contain a 'claims' list.")
        extracted_data = extracted_data["claims"]

    if not isinstance(extracted_data, list):
        raise TypeError("Claim extraction must return a JSON array or a claims object.")

    return extracted_data


def _restore_original_sentence(
    extracted_claim: str,
    original_analysis: str,
) -> str:
    """Restore the complete original sentence containing an extracted claim."""

    normalized_claim = extracted_claim.strip()

    match = re.search(
        re.escape(normalized_claim),
        original_analysis,
        flags=re.IGNORECASE,
    )

    if match is None:
        raise ValueError(
            "Extracted claim is not an exact substring of the original analysis."
        )

    previous_boundaries = list(
        _SENTENCE_BOUNDARY_PATTERN.finditer(
            original_analysis,
            0,
            match.start(),
        )
    )

    sentence_start = previous_boundaries[-1].end() if previous_boundaries else 0

    next_boundary = _SENTENCE_BOUNDARY_PATTERN.search(
        original_analysis,
        match.start(),
    )

    sentence_end = next_boundary.end() if next_boundary else len(original_analysis)

    original_sentence = original_analysis[sentence_start:sentence_end].strip()

    if not original_sentence:
        raise ValueError("Could not restore the original factual sentence.")

    return original_sentence


def validate_evidence_analysis(
    research_question: str,
    retrieved_evidence: str,
    generated_analysis: str,
) -> str:
    """Validate individual claims through sequential local model calls."""

    for value, label in (
        (research_question, "Research question"),
        (retrieved_evidence, "Retrieved evidence"),
        (generated_analysis, "Generated analysis"),
    ):
        if not isinstance(value, str):
            raise TypeError(f"{label} must be a string.")
        if not value.strip():
            raise ValueError(f"{label} must not be empty.")

        # Stage 1: Select factual claims using original sentence indices.
    original_sentences = _split_original_sentences(generated_analysis)

    if not original_sentences:
        raise ValueError("Generated analysis contains no extractable sentences.")

    numbered_sentences = "\n".join(
        f"{index}. {sentence}"
        for index, sentence in enumerate(original_sentences, start=1)
    )

    extraction_prompt = (
        "You are a FACTUAL CLAIM SENTENCE SELECTOR.\n"
        "Your ONLY responsibility is selecting factual sentences "
        "from the numbered original analysis.\n\n"
        "A factual sentence reports a study finding, observation, "
        "association, outcome or scientific result.\n\n"
        "EXAMPLE 1:\n"
        "Input:\n"
        "1. Study A reports an association between sleep duration "
        "and diabetes risk.\n"
        "2. Source: PMID-TEST-001\n"
        "Output: [1]\n\n"
        "EXAMPLE 2:\n"
        "Input:\n"
        "1. Source: PMID-TEST-001\n"
        "2. Study B, PMID-TEST-002\n"
        "Output: []\n\n"
        "RULES:\n"
        "1. Select every complete sentence that states a factual claim.\n"
        "2. Return only the original sentence numbers as integers.\n"
        "3. Never copy, paraphrase, summarize or rewrite sentences.\n"
        "4. Do not select source metadata or citation-only sentences.\n"
        "5. Do not invent sentence numbers.\n"
        "6. Do not classify or evaluate claims.\n"
        "7. If at least one factual sentence is present, select its index.\n\n"
        "Return only a valid JSON array of integers.\n"
        "Return an empty array only when no factual claims are present.\n\n"
        f"Numbered original analysis sentences:\n{numbered_sentences}"
    )

    extraction_response = generate(
        extraction_prompt,
        base_url=OLLAMA_BASE_URL,
        model=EXTRACTION_MODEL,
        timeout_seconds=GENERATION_TIMEOUT_SECONDS,
    )

    extraction_items = _parse_extracted_claims(extraction_response)

    if not extraction_items:
        raise ValueError(
            "Claim extraction selected no factual sentences "
            "from the generated analysis."
        )

    if all(type(item) is int for item in extraction_items):
        for sentence_index in extraction_items:
            if not 1 <= sentence_index <= len(original_sentences):
                raise ValueError(f"Invalid extracted sentence index: {sentence_index}")

        extracted_claims = [
            original_sentences[sentence_index - 1]
            for sentence_index in extraction_items
        ]

    elif all(isinstance(item, str) and item.strip() for item in extraction_items):
        # Backward compatibility for exact original sentence responses.
        extracted_claims = [
            _restore_original_sentence(item, generated_analysis)
            for item in extraction_items
        ]

    else:
        raise ValueError(
            "Extraction must return sentence indices or exact original sentences."
        )

    claims = []
    seen_claims = set()

    for claim in extracted_claims:
        if not isinstance(claim, str) or not claim.strip():
            raise ValueError("Extracted claims must be non-empty strings.")

        if claim not in seen_claims:
            claims.append(claim)
            seen_claims.add(claim)

    # Stage 2: Classify each claim independently.
    supported_claims = []
    unsupported_claims = []
    contradictory_claims = []

    for claim in claims:
        classification_prompt = (
            "You have exactly one task: classify ONE factual claim "
            "against the supplied retrieved evidence.\n\n"
            "CLASSIFICATION LABELS:\n\n"
            "SUPPORTED:\n"
            "Every material detail of the claim is explicitly established "
            "by the supplied evidence.\n\n"
            "UNSUPPORTED:\n"
            "At least one material detail is not explicitly established "
            "by the evidence, and the evidence does not explicitly "
            "establish an incompatible finding.\n\n"
            "CONTRADICTORY:\n"
            "The evidence explicitly establishes a finding that is "
            "incompatible with the claim for the same relevant exposure, "
            "population and outcome.\n\n"
            "CRITICAL DECISION RULES — APPLY IN THIS ORDER:\n\n"
            "1. Check for an explicit contradiction first.\n"
            "   If the evidence explicitly reports the opposite direction "
            "of an association or outcome for the same exposure, "
            "population and outcome, classify as CONTRADICTORY.\n"
            "   An explicit lower-risk finding contradicts a higher-risk "
            "claim, and an explicit higher-risk finding contradicts "
            "a lower-risk claim.\n\n"
            "2. If there is no explicit incompatible finding, classify "
            "as UNSUPPORTED when the evidence lacks the necessary "
            "information or does not establish a material detail.\n\n"
            "3. Classify as SUPPORTED only when every material detail "
            "is explicitly established by the evidence.\n\n"
            "IMPORTANT DISTINCTIONS:\n"
            "- Evidence reports lower risk, claim reports higher risk: "
            "CONTRADICTORY.\n"
            "- Evidence reports higher risk, claim reports lower risk: "
            "CONTRADICTORY.\n"
            "- Evidence reports an association but gives no direction, "
            "claim asserts higher or lower risk: UNSUPPORTED.\n"
            "- Evidence reports an association, claim asserts causation "
            "without explicit causal evidence: UNSUPPORTED.\n"
            "- Evidence concerns a different population or outcome: "
            "UNSUPPORTED unless it explicitly establishes an "
            "incompatible finding for the claim.\n"
            "- Do not classify an explicitly opposite finding as merely "
            "UNSUPPORTED.\n\n"
            "STRICT RULES:\n"
            "- Use only supplied retrieved evidence.\n"
            "- Never infer missing information.\n"
            "- A generic disease name does not establish a specific "
            "disease subtype.\n"
            "- For example, evidence mentioning diabetes alone does "
            "not establish type 2 diabetes.\n"
            "- Never infer causality, population or methodology.\n"
            "- A matching citation does not establish claim support.\n\n"
            "Return exactly one label: SUPPORTED, UNSUPPORTED, "
            "or CONTRADICTORY. Return no explanation.\n\n"
            f"Retrieved evidence:\n{retrieved_evidence.strip()}\n\n"
            f"Single claim to classify:\n{claim}"
        )

        classification_response = generate(
            classification_prompt,
            base_url=OLLAMA_BASE_URL,
            model=VALIDATION_MODEL_CANDIDATE,
            timeout_seconds=GENERATION_TIMEOUT_SECONDS,
        )

        classification = classification_response.strip().upper().rstrip(".")

        if classification == "SUPPORTED":
            supported_claims.append(claim)
        elif classification == "UNSUPPORTED":
            unsupported_claims.append(claim)
        elif classification == "CONTRADICTORY":
            contradictory_claims.append(claim)
        else:
            raise ValueError(
                f"Invalid classification response: {classification_response!r}"
            )

    # Build the validation report without asking the model to write it.
    def format_claims(items: list[str]) -> str:
        if not items:
            return "   - None identified.\n"

        return "".join(f"   - {claim}\n" for claim in items)

    validation_report = (
        "1. Supported Claims:\n"
        f"{format_claims(supported_claims)}\n"
        "2. Unsupported Claims:\n"
        f"{format_claims(unsupported_claims)}\n"
        "3. Contradictory Claims:\n"
        f"{format_claims(contradictory_claims)}"
    )

    # Stage 3: Original analysis integrity.
    analysis_integrity = check_evidence_integrity(
        retrieved_evidence,
        generated_analysis,
    )

    # Stage 3: Generated report integrity.
    validation_report_integrity = check_evidence_integrity(
        retrieved_evidence,
        validation_report,
        analysis_reference=generated_analysis,
    )

    overall_integrity = bool(analysis_integrity["integrity_passed"]) and bool(
        validation_report_integrity["integrity_passed"]
    )

    integrity_section = (
        "\n\nDETERMINISTIC EVIDENCE INTEGRITY CHECKS:\n"
        f"- Overall integrity: {'PASS' if overall_integrity else 'FAIL'}\n"
        "- Original analysis:\n"
        f"  - Fabricated quotations: "
        f"{analysis_integrity['fabricated_quotations']}\n"
        f"  - Unknown source identifiers: "
        f"{analysis_integrity['unknown_source_ids']}\n"
        f"  - Study-to-source mapping status: "
        f"{analysis_integrity['study_source_mapping_status']}\n"
        f"  - Study-to-source mismatches: "
        f"{analysis_integrity['study_source_mismatches']}\n"
        "- Generated validation report:\n"
        f"  - Fabricated quotations: "
        f"{validation_report_integrity['fabricated_quotations']}\n"
        f"  - Original analysis claim quotations: "
        f"{validation_report_integrity['analysis_claim_quotations']}\n"
        f"  - Unknown source identifiers: "
        f"{validation_report_integrity['unknown_source_ids']}\n"
        f"  - Study-to-source mapping status: "
        f"{validation_report_integrity['study_source_mapping_status']}\n"
        f"  - Study-to-source mismatches: "
        f"{validation_report_integrity['study_source_mismatches']}\n"
        "- Semantic classification and deterministic integrity "
        "are separate results.\n"
        "- Deterministic integrity does not establish semantic "
        "claim support."
    )

    return f"{validation_report}{integrity_section}"
