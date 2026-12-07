import re
from collections.abc import Collection

PMID_CITATION_PATTERN = re.compile(r"\[PMID:\s*(\d+)\]")
PMID_BRACKET_PATTERN = re.compile(r"\[[^\]]*PMID[^\]]*(?:\]|$)")

SENTENCE_ENDING_PUNCTUATION = (".", "!", "?")
CLOSING_CHARACTERS = "\"'”’)]}"


class CitationValidationError(ValueError):
    """Raised when an answer contains missing or unsupported PMID citations."""


def _has_sentence_ending_before_citation(
    answer: str,
    citation_start: int,
) -> bool:
    """Check whether a citation follows sentence-ending punctuation."""

    preceding_text = answer[:citation_start].rstrip()

    while preceding_text and preceding_text[-1] in CLOSING_CHARACTERS:
        preceding_text = preceding_text[:-1].rstrip()

    return bool(preceding_text) and preceding_text[-1] in SENTENCE_ENDING_PUNCTUATION


COMMON_ABBREVIATIONS = {
    "e.g",
    "i.e",
    "etc",
    "vs",
    "dr",
    "mr",
    "mrs",
    "prof",
    "fig",
    "no",
}


def _is_sentence_ending(answer: str, position: int) -> bool:
    """Determine whether punctuation marks the end of a sentence."""

    punctuation = answer[position]

    if punctuation not in SENTENCE_ENDING_PUNCTUATION:
        return False

    if punctuation == ".":
        previous_char = answer[position - 1] if position > 0 else ""
        next_char = answer[position + 1] if position + 1 < len(answer) else ""

        if previous_char.isdigit() and next_char.isdigit():
            return False

        prefix = answer[:position].rstrip()
        abbreviation_match = re.search(
            r"([A-Za-z]+(?:\.[A-Za-z]+)*)$",
            prefix,
        )

        if abbreviation_match and abbreviation_match.group(1).lower() in COMMON_ABBREVIATIONS:
            return False

    cursor = position + 1

    while cursor < len(answer) and answer[cursor] in CLOSING_CHARACTERS:
        cursor += 1

    return cursor == len(answer) or answer[cursor].isspace()


def _validate_sentence_citation_coverage(
    answer: str,
    citation_brackets: list[re.Match[str]],
) -> None:
    """Ensure every sentence-ending statement has a following PMID citation."""

    citation_starts = {match.start() for match in citation_brackets}

    for punctuation_match in re.finditer(r"[.!?]", answer):
        position = punctuation_match.start()

        if not _is_sentence_ending(answer, position):
            continue

        cursor = punctuation_match.end()

        while cursor < len(answer) and answer[cursor] in CLOSING_CHARACTERS:
            cursor += 1

        while cursor < len(answer) and answer[cursor].isspace():
            cursor += 1

        if cursor not in citation_starts:
            raise CitationValidationError(
                "Every factual sentence must end with at least one PMID citation."
            )


def validate_answer_citations(
    answer: str,
    allowed_pmids: Collection[str],
) -> tuple[str, ...]:
    """Validate PMID citations, their placement, and their retrieved evidence."""

    if not answer.strip():
        raise CitationValidationError("Answer must not be empty.")

    if not allowed_pmids:
        raise CitationValidationError("Cannot validate citations without retrieved evidence.")

    citation_brackets = list(PMID_BRACKET_PATTERN.finditer(answer))

    if not citation_brackets:
        raise CitationValidationError("Answer must contain at least one PMID citation.")

    cited_pmids: list[str] = []

    # 1. Validate citation format and collect every cited PMID.
    for match in citation_brackets:
        citation = match.group(0)
        citation_match = PMID_CITATION_PATTERN.fullmatch(citation)

        if citation_match is None:
            raise CitationValidationError("Each citation bracket must contain exactly one PMID.")

        cited_pmids.append(citation_match.group(1))

    # 2. Validate citation placement.
    for index, match in enumerate(citation_brackets):
        if index > 0:
            previous_match = citation_brackets[index - 1]
            text_between_citations = answer[previous_match.end() : match.start()]

            if not text_between_citations.strip():
                continue

        if not _has_sentence_ending_before_citation(answer, match.start()):
            raise CitationValidationError("Each citation must follow sentence-ending punctuation.")

    # 3. Ensure every factual sentence has a citation.
    _validate_sentence_citation_coverage(answer, citation_brackets)

    # 4. Reject citations outside the retrieved evidence.
    unsupported_pmids = sorted(set(cited_pmids) - set(allowed_pmids))

    if unsupported_pmids:
        unsupported = ", ".join(unsupported_pmids)
        raise CitationValidationError(f"Answer contains unsupported PMID citations: {unsupported}.")

    return tuple(cited_pmids)
