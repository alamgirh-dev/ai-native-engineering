import json
from io import BytesIO

import pytest

from multi_agent_biomedical_research_assistant import validation
from multi_agent_biomedical_research_assistant.analysis import (
    normalize_pmid_markers,
    remove_unknown_pmids,
)
from multi_agent_biomedical_research_assistant.summarization import (
    StructuredEvidenceSummarizer,
)
from multi_agent_biomedical_research_assistant.validation import (
    OllamaEvidenceValidator,
)

PMID = "12345678"


def fake_ollama(monkeypatch: pytest.MonkeyPatch, respond) -> list[int]:
    """respond(batch) returns the Ollama response body; record batch sizes."""
    sizes: list[int] = []

    def fake_urlopen(request, timeout):
        prompt = json.loads(request.data)["prompt"]
        batch = json.loads(prompt.rsplit("claim candidates:\n", 1)[1])
        sizes.append(len(batch))
        return BytesIO(json.dumps(respond(batch)).encode())

    monkeypatch.setattr(validation, "urlopen", fake_urlopen)
    return sizes


def ok(batch, quote=None):
    checks = [
        {
            "claim_id": claim["claim_id"],
            "verdict": "supported",
            "source_quotes": [{"pmid": PMID, "quote": quote or claim["text"]}],
            "reason": "Stated in the abstract.",
        }
        for claim in batch
    ]
    return {"response": json.dumps({"claim_checks": checks}), "done_reason": "stop"}


def data(count: int) -> tuple[str, list[dict[str, str]]]:
    analysis = "\n".join(f"Finding number {i} was reported." for i in range(1, count + 1))
    return analysis, [{"pmid": PMID, "abstract": analysis}]


def test_many_claims_are_split_into_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    sizes = fake_ollama(monkeypatch, ok)

    result = OllamaEvidenceValidator()(*data(47))

    assert sizes == [8, 8, 8, 8, 8, 7]
    assert len(result["claim_checks"]) == 47
    assert "unverified_count" not in result


def test_truncated_batch_is_retried_claim_by_claim(monkeypatch: pytest.MonkeyPatch) -> None:
    def respond(batch):
        if len(batch) > 1:
            return {"response": '{"claim_checks": [', "done_reason": "length"}
        return ok(batch)

    sizes = fake_ollama(monkeypatch, respond)

    result = OllamaEvidenceValidator()(*data(3))

    assert sizes == [3, 1, 1, 1]
    assert [c["verdict"] for c in result["claim_checks"]] == ["supported"] * 3


def test_one_bad_quote_is_excluded_not_fatal(monkeypatch: pytest.MonkeyPatch) -> None:
    def respond(batch):
        body = ok(batch)
        checks = json.loads(body["response"])["claim_checks"]
        for check in checks:
            if check["claim_id"] == "C002":
                check["source_quotes"][0]["quote"] = "Invented quotation."
        return {**body, "response": json.dumps({"claim_checks": checks})}

    fake_ollama(monkeypatch, respond)

    result = OllamaEvidenceValidator()(*data(3))

    assert result["unverified_count"] == 1
    bad = result["claim_checks"][1]
    assert bad["verdict"] == "unsupported"
    assert bad["source_quotes"] == []
    assert bad["auto_rejected"] is True


def test_headings_and_placeholders_are_not_claims() -> None:
    analysis = (
        "## Evidence-by-Evidence Audit\n"
        "### [PMID: 111]\n"
        "- **Relevance:** Directly relevant\n"
        "- **Population:** Adults with diabetes.\n"
        "- **Comparator:** Not reported in the supplied abstract\n"
        "## Overall Findings\n"
        "Evidence is limited."
    )

    claims = OllamaEvidenceValidator._extract_claim_candidates(analysis)

    assert [(c["text"], c["field"], c["pmids"]) for c in claims] == [
        ("Adults with diabetes.", "Population", ["111"]),
        ("Evidence is limited.", "", []),
    ]


def test_systemic_failure_stops_after_first_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    sizes = fake_ollama(monkeypatch, lambda batch: {"response": "{", "done_reason": "length"})

    with pytest.raises(RuntimeError, match="truncated"):
        OllamaEvidenceValidator()(*data(47))

    assert sizes == [8] + [1] * 8


def test_real_model_format_is_parsed() -> None:
    analysis = normalize_pmid_markers(
        "### Record 1: PMID 43163599\n"
        "- **Numerical findings**: \n"
        "  - HF hospitalization: IR 19.7 vs. 25.5 per 1,000 person-years.\n"
        "- **Author-reported limitations**: Not explicitly stated in the abstract.\n"
        "Both (PMIDs 43030388 and 42826005) were observational."
    )

    claims = OllamaEvidenceValidator._extract_claim_candidates(analysis)

    assert [(c["field"], c["pmids"]) for c in claims] == [
        ("Numerical findings", ["43163599"]),
        ("", ["43030388", "42826005"]),
    ]
    assert "19.7 vs. 25.5" in claims[0]["text"]


def test_batches_never_mix_studies(monkeypatch: pytest.MonkeyPatch) -> None:
    analysis = "### [PMID: 11111]\nFirst result was reported.\n### [PMID: 22222]\nOther result."
    evidence = [{"pmid": p, "abstract": analysis} for p in ("11111", "22222")]
    sizes = fake_ollama(
        monkeypatch,
        lambda batch: {
            "response": json.dumps(
                {
                    "claim_checks": [
                        {
                            "claim_id": c["claim_id"],
                            "verdict": "unsupported",
                            "source_quotes": [],
                            "reason": "No.",
                        }
                        for c in batch
                    ]
                }
            )
        },
    )

    OllamaEvidenceValidator()(analysis, evidence)

    assert sizes == [1, 1]


def test_synthesis_claims_are_listed_separately() -> None:
    check = {
        "claim": "Studies differ.",
        "verdict": "supported",
        "source_quotes": [{"pmid": "11111", "quote": "q"}],
        "synthesis": True,
    }

    answer = StructuredEvidenceSummarizer()("Q?", {"claim_checks": [check]})

    assert answer["summary"].startswith("No claims were validated")
    assert "requires human review)\n\n- Studies differ." in answer["final_answer"]


def test_invented_pmid_sections_are_removed() -> None:
    analysis = (
        "## Audit\n### A\n[PMID: 11111]\nReal finding.\n"
        "### B\n[PMID: 99999]\nCopied finding.\n"
        "## Overall\nSee [PMID: 99999].\nDone."
    )

    cleaned = remove_unknown_pmids(analysis, {"11111"})

    assert "99999" not in cleaned
    assert "Copied finding." not in cleaned
    assert "Real finding." in cleaned
    assert "Done." in cleaned
