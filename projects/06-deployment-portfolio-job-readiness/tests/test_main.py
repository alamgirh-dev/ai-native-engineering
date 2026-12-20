from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.main import app


def test_app_is_initialized() -> None:
    assert isinstance(app, FastAPI)
    assert app.title == "Production-Ready Multi-Agent RAG Platform"


def test_health_endpoint() -> None:
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_query_plan_endpoint(monkeypatch) -> None:
    expected_plan = "1. Identify relevant study designs."

    captured: dict[str, str] = {}

    def fake_plan_research_question(question: str) -> str:
        captured["question"] = question
        return expected_plan

    monkeypatch.setattr(
        "backend.main.plan_research_question",
        fake_plan_research_question,
    )

    with TestClient(app) as client:
        response = client.post(
            "/agents/query-plan",
            json={"question": "What is the association between sleep and diabetes?"},
        )

    assert response.status_code == 200
    assert response.json() == {"query_plan": expected_plan}
    assert captured["question"] == (
        "What is the association between sleep and diabetes?"
    )


def test_evidence_analysis_endpoint(monkeypatch) -> None:
    expected_analysis = "Study A reports an association. Source: PMID-TEST-001"

    captured: dict[str, str] = {}

    def fake_analyze_evidence(
        research_question: str,
        retrieved_evidence: str,
    ) -> str:
        captured["research_question"] = research_question
        captured["retrieved_evidence"] = retrieved_evidence
        return expected_analysis

    monkeypatch.setattr(
        "backend.main.analyze_evidence",
        fake_analyze_evidence,
    )

    with TestClient(app) as client:
        response = client.post(
            "/agents/evidence-analysis",
            json={
                "research_question": "What does the study report?",
                "retrieved_evidence": "Study A reports an association.",
            },
        )

    assert response.status_code == 200
    assert response.json() == {"analysis": expected_analysis}
    assert captured == {
        "research_question": "What does the study report?",
        "retrieved_evidence": "Study A reports an association.",
    }


def test_evidence_validation_endpoint(monkeypatch) -> None:
    expected_report = "1. Supported Claims:\n   - Study A reports an association."

    captured: dict[str, str] = {}

    def fake_validate_evidence_analysis(
        research_question: str,
        retrieved_evidence: str,
        generated_analysis: str,
    ) -> str:
        captured["research_question"] = research_question
        captured["retrieved_evidence"] = retrieved_evidence
        captured["generated_analysis"] = generated_analysis
        return expected_report

    monkeypatch.setattr(
        "backend.main.validate_evidence_analysis",
        fake_validate_evidence_analysis,
    )

    with TestClient(app) as client:
        response = client.post(
            "/agents/evidence-validation",
            json={
                "research_question": "What does the study report?",
                "retrieved_evidence": "Study A reports an association.",
                "generated_analysis": (
                    "Study A reports an association. Source: PMID-TEST-001"
                ),
            },
        )

    assert response.status_code == 200
    assert response.json() == {"validation_report": expected_report}
    assert captured == {
        "research_question": "What does the study report?",
        "retrieved_evidence": "Study A reports an association.",
        "generated_analysis": ("Study A reports an association. Source: PMID-TEST-001"),
    }


def test_query_plan_endpoint_rejects_blank_question() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/agents/query-plan",
            json={"question": "   "},
        )

    assert response.status_code == 422


def test_evidence_workflow_endpoint(monkeypatch) -> None:
    expected = {
        "generated_analysis": "Study A reports an association.",
        "validation_report": "Supported.",
    }

    captured: dict[str, str] = {}

    def fake_workflow(
        research_question: str,
        retrieved_evidence: str,
    ) -> dict[str, str]:
        captured["research_question"] = research_question
        captured["retrieved_evidence"] = retrieved_evidence
        return expected

    monkeypatch.setattr(
        "backend.main.run_evidence_workflow",
        fake_workflow,
    )

    with TestClient(app) as client:
        response = client.post(
            "/agents/evidence-workflow",
            json={
                "research_question": "What does the study report?",
                "retrieved_evidence": "Study A reports an association.",
            },
        )

    assert response.status_code == 200
    assert response.json() == expected
    assert captured == {
        "research_question": "What does the study report?",
        "retrieved_evidence": "Study A reports an association.",
    }
