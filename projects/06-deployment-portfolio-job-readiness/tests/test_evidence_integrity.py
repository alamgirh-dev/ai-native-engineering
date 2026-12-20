import pytest

from backend.agents.evidence_integrity import check_evidence_integrity


def test_evidence_integrity_accepts_exact_supported_quotation() -> None:
    evidence = (
        'Study A reports: "Sleep duration is associated with diabetes risk." '
        "Source: PMID-TEST-001"
    )
    analysis = (
        'Study A states: "Sleep duration is associated with diabetes risk." '
        "Source: PMID-TEST-001"
    )

    result = check_evidence_integrity(evidence, analysis)

    assert result["integrity_passed"] is True
    assert result["checked_quotation_count"] == 1
    assert result["fabricated_quotations"] == []
    assert result["unknown_source_ids"] == []
    assert result["study_source_mapping_status"] == "PASS"


def test_evidence_integrity_rejects_fabricated_quotation() -> None:
    evidence = (
        "Study A reports an association between sleep duration "
        "and diabetes risk. Source: PMID-TEST-001"
    )
    analysis = (
        'Study A states: "Reduced sleep increases type 2 diabetes risk." '
        "Source: PMID-TEST-001"
    )

    result = check_evidence_integrity(evidence, analysis)

    assert result["integrity_passed"] is False
    assert result["checked_quotation_count"] == 1
    assert result["fabricated_quotations"] == [
        "Reduced sleep increases type 2 diabetes risk."
    ]


def test_evidence_integrity_detects_unknown_source_identifier() -> None:
    evidence = "Study A reports an association. Source: PMID-TEST-001"
    analysis = "Study A reports an association. Source: PMID-TEST-999"

    result = check_evidence_integrity(evidence, analysis)

    assert result["integrity_passed"] is False
    assert result["unknown_source_ids"] == ["PMID-TEST-999"]


def test_evidence_integrity_accepts_correct_study_source_mapping() -> None:
    evidence = (
        "Study A reports an association. Source: PMID-TEST-001\n"
        "Study B reports participant enrollment procedures. "
        "Source: PMID-TEST-002"
    )
    analysis = "Study A reports an association. Source: PMID-TEST-001"

    result = check_evidence_integrity(evidence, analysis)

    assert result["integrity_passed"] is True
    assert result["study_source_mapping_checked"] is True
    assert result["study_source_mapping_status"] == "PASS"
    assert result["study_source_mismatches"] == []


def test_evidence_integrity_rejects_incorrect_study_source_mapping() -> None:
    evidence = (
        "Study A reports an association. Source: PMID-TEST-001\n"
        "Study B reports participant enrollment procedures. "
        "Source: PMID-TEST-002"
    )
    analysis = "Study A reports an association. Source: PMID-TEST-002"

    result = check_evidence_integrity(evidence, analysis)

    assert result["integrity_passed"] is False
    assert result["study_source_mapping_checked"] is True
    assert result["study_source_mapping_status"] == "FAIL"
    assert result["study_source_mismatches"] == [
        {
            "study": "Study a",
            "cited_source_id": "PMID-TEST-002",
            "expected_source_ids": ["PMID-TEST-001"],
        }
    ]


def test_evidence_integrity_accepts_quotation_from_original_analysis() -> None:
    evidence = (
        "Study A reports an association between sleep duration "
        "and diabetes risk. Source: PMID-TEST-001"
    )
    original_analysis = (
        "Study A found that reduced sleep increases type 2 diabetes risk. "
        "Source: PMID-TEST-001"
    )
    generated_report = (
        'Unsupported claim: "Study A found that reduced sleep increases '
        'type 2 diabetes risk." Source: PMID-TEST-001'
    )

    result = check_evidence_integrity(
        evidence,
        generated_report,
        analysis_reference=original_analysis,
    )

    assert result["integrity_passed"] is True
    assert result["fabricated_quotations"] == []
    assert result["analysis_claim_quotations"] == [
        "Study A found that reduced sleep increases type 2 diabetes risk."
    ]


def test_evidence_integrity_accepts_nested_original_analysis_quotation() -> None:
    evidence = (
        "Study A reports an association between sleep duration "
        "and diabetes risk. Source: PMID-TEST-001"
    )
    original_analysis = (
        "Study A states: 'Reduced sleep increases type 2 diabetes risk.' "
        "Source: PMID-TEST-001"
    )
    generated_report = (
        "The claim \"Study A states: 'Reduced sleep increases type 2 "
        "diabetes risk.'\" is unsupported. Source: PMID-TEST-001"
    )

    result = check_evidence_integrity(
        evidence,
        generated_report,
        analysis_reference=original_analysis,
    )

    assert result["integrity_passed"] is True
    assert result["fabricated_quotations"] == []
    assert len(result["analysis_claim_quotations"]) == 1


def test_evidence_integrity_rejects_unrelated_report_quotation() -> None:
    evidence = (
        "Study A reports an association between sleep duration "
        "and diabetes risk. Source: PMID-TEST-001"
    )
    original_analysis = (
        "Study A reports an association between sleep duration "
        "and diabetes risk. Source: PMID-TEST-001"
    )
    generated_report = (
        '"Study A found a statistically significant reduction in risk." '
        "Source: PMID-TEST-001"
    )

    result = check_evidence_integrity(
        evidence,
        generated_report,
        analysis_reference=original_analysis,
    )

    assert result["integrity_passed"] is False
    assert result["fabricated_quotations"] == [
        "Study A found a statistically significant reduction in risk."
    ]
    assert result["analysis_claim_quotations"] == []


@pytest.mark.parametrize(
    ("evidence", "analysis", "expected_error"),
    [
        ("", "Analysis", ValueError),
        ("Evidence", "", ValueError),
        (123, "Analysis", TypeError),
        ("Evidence", None, TypeError),
    ],
)
def test_evidence_integrity_rejects_invalid_inputs(
    evidence: object,
    analysis: object,
    expected_error: type[Exception],
) -> None:
    with pytest.raises(expected_error):
        check_evidence_integrity(evidence, analysis)


def test_evidence_integrity_rejects_invalid_analysis_reference() -> None:
    with pytest.raises(TypeError):
        check_evidence_integrity(
            "Study A reports an association. Source: PMID-TEST-001",
            "Study A reports an association. Source: PMID-TEST-001",
            analysis_reference=123,
        )


def test_evidence_integrity_ignores_ambiguous_multi_study_report_segment() -> None:
    evidence = (
        "Study A: An observational study reports an association between "
        "sleep duration and diabetes risk. Source: PMID-TEST-001\n"
        "Study B: Participant enrollment procedures are described; no finding "
        "about sleep duration and diabetes risk is reported. "
        "Source: PMID-TEST-002"
    )

    generated_report = (
        "The claim that Study A reports an association between sleep "
        "duration and diabetes risk is supported by the evidence "
        "(PMID-TEST-001). "
        "However, since the generated analysis incorrectly attributes "
        "Study B as the source for this claim, there is a mismatch in "
        "the citation. The actual supported claim is Study A "
        "(PMID-TEST-001). "
        "Study B does not contain the finding (PMID-TEST-002)."
    )

    result = check_evidence_integrity(evidence, generated_report)

    assert result["study_source_mapping_checked"] is True
    assert result["study_source_mapping_status"] == "PASS"
    assert result["study_source_mismatches"] == []
