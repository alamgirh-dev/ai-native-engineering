"""Deterministic integrity checks for supplied biomedical evidence."""

import re

QUOTED_TEXT_PATTERN = re.compile(
    r"""(?P<double>"[^"\r\n]+")|"""
    r"""(?P<single>'[^'\r\n]+')|"""
    r"""(?P<curly_double>“[^”\r\n]+”)|"""
    r"""(?P<curly_single>‘[^’\r\n]+’)"""
)

SOURCE_ID_PATTERN = re.compile(
    r"\bPMID\s*[-:]\s*([A-Za-z0-9][A-Za-z0-9-]*)",
    re.IGNORECASE,
)

STUDY_LABEL_PATTERN = re.compile(r"\bStudy\s+([A-Za-z0-9][A-Za-z0-9_-]*)\b")


def _extract_quotations(text: str) -> list[str]:
    """Extract single-line quoted passages from generated text."""

    return [match.group()[1:-1] for match in QUOTED_TEXT_PATTERN.finditer(text)]


def _extract_source_ids(text: str) -> set[str]:
    """Extract and normalize PMID identifiers."""

    return {
        f"PMID-{match.group(1).upper()}" for match in SOURCE_ID_PATTERN.finditer(text)
    }


def _extract_source_segments(text: str) -> list[tuple[str, str]]:
    """Extract text segments ending with their source identifiers."""

    segments: list[tuple[str, str]] = []
    previous_end = 0

    for match in SOURCE_ID_PATTERN.finditer(text):
        segment = text[previous_end : match.start()]
        source_id = f"PMID-{match.group(1).upper()}"

        segments.append((segment, source_id))
        previous_end = match.end()

    return segments


def _extract_study_source_map(
    retrieved_evidence: str,
) -> dict[str, set[str]]:
    """Map unambiguous study labels to their supplied source IDs."""

    study_source_map: dict[str, set[str]] = {}

    for segment, source_id in _extract_source_segments(retrieved_evidence):
        study_labels = {
            match.group(1).casefold() for match in STUDY_LABEL_PATTERN.finditer(segment)
        }

        if len(study_labels) != 1:
            continue

        study_label = next(iter(study_labels))

        study_source_map.setdefault(study_label, set()).add(source_id)

    return study_source_map


def _find_study_source_mismatches(
    generated_text: str,
    study_source_map: dict[str, set[str]],
) -> tuple[list[dict[str, object]], bool]:
    """Find explicit, unambiguous study-to-source attribution mismatches."""

    mismatches: list[dict[str, object]] = []
    mapping_checked = False

    for segment, cited_source_id in _extract_source_segments(generated_text):
        study_labels = {
            match.group(1).casefold() for match in STUDY_LABEL_PATTERN.finditer(segment)
        }

        # Multiple study labels make this citation segment ambiguous.
        if len(study_labels) != 1:
            continue

        study_label = next(iter(study_labels))
        expected_source_ids = study_source_map.get(study_label)

        if expected_source_ids is None:
            continue

        mapping_checked = True

        if cited_source_id not in expected_source_ids:
            mismatches.append(
                {
                    "study": f"Study {study_label}",
                    "cited_source_id": cited_source_id,
                    "expected_source_ids": sorted(expected_source_ids),
                }
            )

    return mismatches, mapping_checked


def _is_quoted_analysis_claim(
    quotation: str,
    analysis_reference: str,
) -> bool:
    """Check whether a report quotation refers to the original analysis."""

    if quotation in analysis_reference:
        return True

    nested_quotations = _extract_quotations(quotation)

    return any(nested_quote in analysis_reference for nested_quote in nested_quotations)


def check_evidence_integrity(
    retrieved_evidence: str,
    generated_analysis: str,
    *,
    analysis_reference: str | None = None,
) -> dict[str, object]:
    """Check quotation, source ID, and explicit study-source integrity.

    Quotations matching analysis_reference are classified separately.
    They are not treated as supporting evidence.

    This function does not establish general semantic claim support.
    """

    if not isinstance(retrieved_evidence, str):
        raise TypeError("Retrieved evidence must be a string.")

    if not isinstance(generated_analysis, str):
        raise TypeError("Generated analysis must be a string.")

    if analysis_reference is not None and not isinstance(analysis_reference, str):
        raise TypeError("Analysis reference must be a string or None.")

    if not retrieved_evidence.strip():
        raise ValueError("Retrieved evidence must not be empty.")

    if not generated_analysis.strip():
        raise ValueError("Generated analysis must not be empty.")

    quotations = _extract_quotations(generated_analysis)

    fabricated_quotations: list[str] = []
    analysis_claim_quotations: list[str] = []

    for quotation in quotations:
        if quotation in retrieved_evidence:
            continue

        if analysis_reference is not None and _is_quoted_analysis_claim(
            quotation,
            analysis_reference,
        ):
            analysis_claim_quotations.append(quotation)
            continue

        fabricated_quotations.append(quotation)

    evidence_source_ids = _extract_source_ids(retrieved_evidence)
    analysis_source_ids = _extract_source_ids(generated_analysis)

    unknown_source_ids = sorted(analysis_source_ids - evidence_source_ids)

    study_source_map = _extract_study_source_map(retrieved_evidence)

    study_source_mismatches, mapping_checked = _find_study_source_mismatches(
        generated_analysis,
        study_source_map,
    )

    if study_source_mismatches:
        study_source_mapping_status = "FAIL"
    elif mapping_checked:
        study_source_mapping_status = "PASS"
    else:
        study_source_mapping_status = "NOT_CHECKED"

    integrity_passed = (
        not fabricated_quotations
        and not unknown_source_ids
        and not study_source_mismatches
    )

    return {
        "integrity_passed": integrity_passed,
        "checked_quotation_count": len(quotations),
        "fabricated_quotations": fabricated_quotations,
        "analysis_claim_quotations": analysis_claim_quotations,
        "evidence_source_ids": sorted(evidence_source_ids),
        "analysis_source_ids": sorted(analysis_source_ids),
        "unknown_source_ids": unknown_source_ids,
        "study_source_mapping_checked": mapping_checked,
        "study_source_mapping_status": study_source_mapping_status,
        "study_source_mismatches": study_source_mismatches,
    }
