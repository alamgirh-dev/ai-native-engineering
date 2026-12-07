import pytest

from biomedical_rag.citation_validation import (
    CitationValidationError,
    validate_answer_citations,
)


def test_accepts_citations_from_retrieved_evidence() -> None:
    answer = "Anticoagulation may reduce stroke risk. [PMID: 12345678]"

    result = validate_answer_citations(
        answer,
        allowed_pmids={"12345678", "87654321"},
    )

    assert result == ("12345678",)


def test_accepts_multiple_valid_citations() -> None:
    answer = "The studies report relevant findings. [PMID: 12345678] [PMID: 87654321]"

    result = validate_answer_citations(
        answer,
        allowed_pmids={"12345678", "87654321"},
    )

    assert result == ("12345678", "87654321")


def test_accepts_repeated_valid_citations() -> None:
    answer = "The first study supports this finding. [PMID: 12345678] The same study reports another detail. [PMID: 12345678]"

    result = validate_answer_citations(
        answer,
        allowed_pmids={"12345678"},
    )

    assert result == ("12345678", "12345678")


def test_rejects_empty_answer() -> None:
    with pytest.raises(
        CitationValidationError,
        match="Answer must not be empty",
    ):
        validate_answer_citations(
            "   ",
            allowed_pmids={"12345678"},
        )


def test_rejects_empty_retrieved_evidence() -> None:
    with pytest.raises(
        CitationValidationError,
        match="without retrieved evidence",
    ):
        validate_answer_citations(
            "Some answer [PMID: 12345678].",
            allowed_pmids=set(),
        )


def test_rejects_answer_without_citations() -> None:
    with pytest.raises(
        CitationValidationError,
        match="at least one PMID citation",
    ):
        validate_answer_citations(
            "Anticoagulation may reduce stroke risk.",
            allowed_pmids={"12345678"},
        )


def test_rejects_unsupported_pmid() -> None:
    with pytest.raises(
        CitationValidationError,
        match="unsupported PMID citations: 99999999",
    ):
        validate_answer_citations(
            "The study supports this finding. [PMID: 99999999]",
            allowed_pmids={"12345678"},
        )


def test_rejects_mixed_valid_and_unsupported_pmids() -> None:
    with pytest.raises(
        CitationValidationError,
        match="99999999",
    ):
        validate_answer_citations(
            "The first study reports this finding. [PMID: 12345678] The second study reports another finding. [PMID: 99999999]",
            allowed_pmids={"12345678"},
        )


def test_rejects_multiple_unsupported_pmids() -> None:
    with pytest.raises(
        CitationValidationError,
        match="88888888, 99999999",
    ):
        validate_answer_citations(
            "One study reports a finding. [PMID: 99999999] Another study reports a different finding. [PMID: 88888888]",
            allowed_pmids={"12345678"},
        )


def test_rejects_combined_pmid_citations_inside_one_bracket() -> None:
    answer = (
        "The first study supports this finding. [PMID: 12345678] "
        "The second study reports another finding. "
        "[PMID: 12345678, PMID: 87654321]"
    )

    with pytest.raises(
        CitationValidationError,
        match="Each citation bracket must contain exactly one PMID",
    ):
        validate_answer_citations(
            answer,
            allowed_pmids={"12345678", "87654321"},
        )


def test_rejects_citation_not_at_end_of_sentence() -> None:
    answer = "The study reported an association [PMID: 12345678] but causation was not established."

    with pytest.raises(
        CitationValidationError,
        match="must follow sentence-ending punctuation",
    ):
        validate_answer_citations(
            answer,
            allowed_pmids={"12345678"},
        )


def test_accepts_adjacent_single_pmid_citations_after_sentence_punctuation() -> None:
    answer = "The studies report relevant findings. [PMID: 12345678] [PMID: 87654321]"

    result = validate_answer_citations(
        answer,
        allowed_pmids={"12345678", "87654321"},
    )

    assert result == ("12345678", "87654321")


def test_rejects_uncited_sentence_after_a_valid_citation() -> None:
    answer = (
        "FHIR supports real-time data exchange. [PMID: 12345678] "
        "OMOP standardizes data for secondary analysis."
    )

    with pytest.raises(
        CitationValidationError,
        match="Every factual sentence must end with at least one PMID citation",
    ):
        validate_answer_citations(
            answer,
            allowed_pmids={"12345678"},
        )


def test_rejects_unclosed_pmid_bracket_after_valid_citation() -> None:
    answer = "The study reports an association. [PMID: 12345678] [PMID:"

    with pytest.raises(
        CitationValidationError,
        match="Each citation bracket must contain exactly one PMID",
    ):
        validate_answer_citations(
            answer,
            allowed_pmids={"12345678"},
        )
