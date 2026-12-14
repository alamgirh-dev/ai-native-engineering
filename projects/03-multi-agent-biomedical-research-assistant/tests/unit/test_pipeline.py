"""Representative end-to-end cases using fake PubMed and Ollama services."""

import json
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from multi_agent_biomedical_research_assistant import (
    analysis,
    api,
    pipeline,
    planning,
    retrieval,
    validation,
)

QUESTION = "Among adults with cardiovascular conditions, what cardiovascular outcomes occur?"
PMID = "11111111"
ABSTRACT = "Heart failure hospitalization was reported."
AGENTS = ["query_planning", "retrieval", "evidence_analysis", "validation", "summarization"]


class Services:
    """Fake network. Toggle the attributes to reproduce observed failures."""

    def __init__(self) -> None:
        self.found = True
        self.validation_up = True
        self.analysis_text = f"### [PMID: {PMID}]\n{ABSTRACT}"
        self.analysis_calls = 0

    def __call__(self, request, timeout):
        url = request.full_url

        if "esearch" in url:
            ids = f"<Id>{PMID}</Id>" if self.found else ""
            return BytesIO(f"<r><IdList>{ids}</IdList></r>".encode())

        if "efetch" in url:
            return BytesIO(
                f"<s><PubmedArticle><MedlineCitation><PMID>{PMID}</PMID><Article>"
                f"<ArticleTitle>T</ArticleTitle><Abstract><AbstractText>{ABSTRACT}"
                "</AbstractText></Abstract></Article></MedlineCitation></PubmedArticle></s>".encode()
            )

        prompt = json.loads(request.data)["prompt"]

        if "query planner" in prompt:
            plan = {
                "core_dimensions": {
                    "population": "adults",
                    "condition": "cardiovascular conditions",
                    "primary_outcome": "MACE",
                },
                "subtasks": ["a", "b", "c"],
            }
            return BytesIO(json.dumps({"response": json.dumps(plan)}).encode())

        if "Evidence Analysis Agent" in prompt:
            self.analysis_calls += 1
            chunk = {"response": self.analysis_text, "done": True}
            return BytesIO((json.dumps(chunk) + "\n").encode())

        if not self.validation_up:
            raise TimeoutError

        batch = json.loads(prompt.rsplit("claim candidates:\n", 1)[1])
        checks = [
            {
                "claim_id": claim["claim_id"],
                "verdict": "supported",
                "source_quotes": [{"pmid": PMID, "quote": ABSTRACT}],
                "reason": "Stated.",
            }
            for claim in batch
        ]
        return BytesIO(json.dumps({"response": json.dumps({"claim_checks": checks})}).encode())


@pytest.fixture
def services(monkeypatch: pytest.MonkeyPatch) -> Services:
    fake = Services()

    for module in (planning, retrieval, analysis, validation):
        monkeypatch.setattr(module, "urlopen", fake)

    return fake


def run(tmp_path: Path, run_id: str = "r1", question: str | None = QUESTION):
    return pipeline.run_research(run_id, question, checkpoint_path=tmp_path / "c.sqlite")


def test_successful_run_has_citations_trace_and_limitations(services, tmp_path) -> None:
    outcome = run(tmp_path)

    assert outcome["status"] == "completed"
    assert [step["agent"] for step in outcome["workflow_trace"]] == AGENTS
    assert f"[PMID: {PMID}]" in outcome["state"]["final_answer"]
    assert "## Limitations" in outcome["state"]["final_answer"]


def test_resume_repeats_only_the_failed_stages(services, tmp_path) -> None:
    services.validation_up = False
    failed = run(tmp_path)

    assert failed["status"] == "failed"
    assert failed["failed_agent"] == "validation"
    assert failed["workflow_trace"][-1]["status"] == "failed"

    services.validation_up = True
    resumed = run(tmp_path, question=None)

    assert resumed["status"] == "completed"
    assert services.analysis_calls == 1


def test_no_abstracts_stops_before_the_model_can_invent_studies(services, tmp_path) -> None:
    services.found = False

    outcome = run(tmp_path)

    assert outcome["failed_agent"] == "retrieval"
    assert services.analysis_calls == 0


def test_resume_after_retrieval_failure_has_no_duplicate_trace(services, tmp_path) -> None:
    services.found = False
    run(tmp_path)

    services.found = True
    resumed = run(tmp_path, question=None)

    assert resumed["status"] == "completed"
    assert [step["agent"] for step in resumed["workflow_trace"]] == AGENTS


def test_invented_study_is_removed(services, tmp_path) -> None:
    services.analysis_text += "\n### [PMID: 99999999]\nAn invented result."

    outcome = run(tmp_path)

    assert outcome["status"] == "completed"
    assert "99999999" not in outcome["state"]["final_answer"]


def test_run_id_cannot_be_reused_for_another_question(services, tmp_path) -> None:
    run(tmp_path)

    with pytest.raises(ValueError, match="different question"):
        run(tmp_path, question="Another question?")


def test_api_health_and_research(services, monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    client = TestClient(api.app)

    assert client.get("/health").json()["status"] == "healthy"

    response = client.post("/research", json={"question": QUESTION})

    assert response.status_code == 200
    assert response.json()["retrieved_pmids"] == [PMID]
    assert client.post("/research", json={}).status_code == 422
