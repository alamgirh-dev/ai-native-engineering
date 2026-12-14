import json
from unittest.mock import MagicMock, Mock

import pytest

from multi_agent_biomedical_research_assistant import planning
from multi_agent_biomedical_research_assistant.planning import (
    FallbackSubtaskPlanner,
    OllamaSubtaskPlanner,
    create_query_planning_node,
)


def test_query_planning_node_returns_planned_subtasks() -> None:
    question = "What are the cardiovascular effects of a treatment?"
    subtasks = [
        "Identify relevant cardiovascular studies.",
        "Extract reported cardiovascular outcomes.",
    ]
    planner = Mock(return_value=subtasks)

    node = create_query_planning_node(planner)

    result = node({"question": question})

    planner.assert_called_once_with(question)
    assert result == {"subtasks": subtasks}


def test_query_planning_node_rejects_empty_question() -> None:
    planner = Mock()
    node = create_query_planning_node(planner)

    with pytest.raises(ValueError, match="research question must not be empty"):
        node({"question": "   "})

    planner.assert_not_called()


def test_query_planning_node_rejects_empty_subtasks() -> None:
    planner = Mock(return_value=[])
    node = create_query_planning_node(planner)

    with pytest.raises(ValueError, match="planner must return non-empty subtasks"):
        node({"question": "A biomedical research question"})


def test_query_planning_node_rejects_blank_subtask() -> None:
    planner = Mock(return_value=["Valid subtask", "   "])
    node = create_query_planning_node(planner)

    with pytest.raises(ValueError, match="planner must return non-empty subtasks"):
        node({"question": "A biomedical research question"})


def _mock_ollama_response(generated_text: str) -> MagicMock:
    response = MagicMock()
    response.__enter__.return_value = response
    response.read.return_value = json.dumps({"response": generated_text}).encode("utf-8")
    return response


def test_ollama_subtask_planner_sends_expected_request(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    question = "What cardiovascular outcomes are reported in adults with type 2 diabetes?"

    core_dimensions = {
        "population": "adults",
        "condition": "type 2 diabetes",
        "primary_outcome": "cardiovascular outcomes",
    }

    subtasks = [
        (
            "adults AND type 2 diabetes AND cardiovascular outcomes "
            "AND (MACE OR heart failure OR stroke)"
        ),
        (
            "adults AND type 2 diabetes AND cardiovascular outcomes "
            "AND (cohort OR randomized controlled trial)"
        ),
        (
            "adults AND type 2 diabetes AND cardiovascular outcomes "
            "AND (limitations OR bias OR confounding)"
        ),
    ]

    generated_text = json.dumps(
        {
            "core_dimensions": core_dimensions,
            "subtasks": subtasks,
        }
    )

    captured: dict[str, object] = {}

    def fake_urlopen(request, timeout):
        captured["request"] = request
        captured["timeout"] = timeout
        return _mock_ollama_response(generated_text)

    monkeypatch.setattr(planning, "urlopen", fake_urlopen)

    planner = OllamaSubtaskPlanner(
        model="qwen3.5:4b-q4_K_M",
        base_url="http://localhost:11434",
        timeout=30,
    )

    result = planner(question)

    expected_subtasks = [
        (
            '("adults" AND "type 2 diabetes" AND "cardiovascular outcomes") '
            "AND (adults AND type 2 diabetes AND cardiovascular outcomes "
            "AND (MACE OR heart failure OR stroke))"
        ),
        (
            '("adults" AND "type 2 diabetes" AND "cardiovascular outcomes") '
            "AND (adults AND type 2 diabetes AND cardiovascular outcomes "
            "AND (cohort OR randomized controlled trial))"
        ),
        (
            '("adults" AND "type 2 diabetes" AND "cardiovascular outcomes") '
            "AND (adults AND type 2 diabetes AND cardiovascular outcomes "
            "AND (limitations OR bias OR confounding))"
        ),
    ]

    assert result == expected_subtasks

    request = captured["request"]
    assert isinstance(request, planning.Request)

    payload = json.loads(request.data.decode("utf-8"))

    assert request.full_url == "http://localhost:11434/api/generate"
    assert request.get_method() == "POST"
    assert captured["timeout"] == 30
    assert payload["model"] == "qwen3.5:4b-q4_K_M"
    assert payload["stream"] is False
    assert payload["format"] == "json"
    assert payload["think"] is False
    assert payload["options"] == {
        "temperature": 0,
        "num_predict": 1024,
        "num_ctx": 2048,
    }
    assert question in payload["prompt"]
    assert capsys.readouterr().out == (
        "[Query Planning Agent] Using Ollama model: qwen3.5:4b-q4_K_M\n"
    )


def test_ollama_subtask_planner_rejects_invalid_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        planning,
        "urlopen",
        lambda request, timeout: _mock_ollama_response("invalid json"),
    )

    planner = OllamaSubtaskPlanner()

    with pytest.raises(ValueError, match="Ollama returned invalid JSON"):
        planner("A biomedical research question")


@pytest.mark.parametrize(
    ("subtasks", "error_message"),
    [
        (
            [],
            "Ollama must return exactly three research queries",
        ),
        (
            [
                ("adults AND type 2 diabetes AND cardiovascular outcomes AND (MACE OR stroke)"),
                "   ",
                ("adults AND type 2 diabetes AND cardiovascular outcomes AND cohort"),
            ],
            "Ollama returned an invalid subtask",
        ),
        (
            [
                ("adults AND type 2 diabetes AND cardiovascular outcomes AND (MACE OR stroke)"),
                123,
                ("adults AND type 2 diabetes AND cardiovascular outcomes AND cohort"),
            ],
            "Ollama returned an invalid subtask",
        ),
    ],
)
def test_ollama_subtask_planner_rejects_invalid_subtasks(
    monkeypatch: pytest.MonkeyPatch,
    subtasks: list[object],
    error_message: str,
) -> None:
    question = "What cardiovascular outcomes are reported in adults with type 2 diabetes?"

    generated_text = json.dumps(
        {
            "core_dimensions": {
                "population": "adults",
                "condition": "type 2 diabetes",
                "primary_outcome": "cardiovascular outcomes",
            },
            "subtasks": subtasks,
        }
    )

    monkeypatch.setattr(
        planning,
        "urlopen",
        lambda request, timeout: _mock_ollama_response(generated_text),
    )

    planner = OllamaSubtaskPlanner()

    with pytest.raises(ValueError, match=error_message):
        planner(question)


@pytest.mark.parametrize(
    ("core_dimensions", "question", "exception_type", "error_message"),
    [
        (
            None,
            "A biomedical research question",
            TypeError,
            "Ollama returned no valid core dimensions",
        ),
        (
            {
                "population": "",
                "condition": "type 2 diabetes",
                "primary_outcome": "cardiovascular outcomes",
            },
            "What cardiovascular outcomes are reported in adults with type 2 diabetes?",
            ValueError,
            "Ollama returned an invalid population dimension",
        ),
        (
            {
                "population": "children",
                "condition": "type 2 diabetes",
                "primary_outcome": "cardiovascular outcomes",
            },
            "What cardiovascular outcomes are reported in adults with type 2 diabetes?",
            ValueError,
            "Ollama returned a population not found in the research question",
        ),
    ],
)
def test_ollama_subtask_planner_rejects_invalid_core_dimensions(
    monkeypatch: pytest.MonkeyPatch,
    core_dimensions: object,
    question: str,
    exception_type: type[Exception],
    error_message: str,
) -> None:
    generated_text = json.dumps(
        {
            "core_dimensions": core_dimensions,
            "subtasks": [
                "adults AND type 2 diabetes AND cardiovascular outcomes AND MACE",
                "adults AND type 2 diabetes AND cardiovascular outcomes AND cohort",
                "adults AND type 2 diabetes AND cardiovascular outcomes AND bias",
            ],
        }
    )

    monkeypatch.setattr(
        planning,
        "urlopen",
        lambda request, timeout: _mock_ollama_response(generated_text),
    )

    planner = OllamaSubtaskPlanner()

    with pytest.raises(exception_type, match=error_message):
        planner(question)


@pytest.mark.parametrize(
    ("subtasks", "error_message"),
    [
        (
            [
                "adults AND type 2 diabetes AND cardiovascular outcomes AND cohort",
                "adults AND type 2 diabetes AND cardiovascular outcomes AND cohort",
                "adults AND type 2 diabetes AND cardiovascular outcomes AND cohort",
            ],
            "Ollama returned duplicate research queries",
        ),
        (
            [
                "adults type 2 diabetes cardiovascular outcomes MACE",
                "adults AND type 2 diabetes AND cardiovascular outcomes AND cohort",
                "adults AND type 2 diabetes AND cardiovascular outcomes AND bias",
            ],
            "A generated query has no PubMed Boolean operator",
        ),
        (
            [
                "adults AND type 2 diabetes AND cardiovascular outcomes AND MACE",
                "adults AND type 2 diabetes AND cardiovascular outcomes AND research",
                "adults AND type 2 diabetes AND cardiovascular outcomes AND bias",
            ],
            "The second query contains no recognizable study-design term",
        ),
        (
            [
                "adults AND type 2 diabetes AND cardiovascular outcomes AND MACE",
                "adults AND type 2 diabetes AND cardiovascular outcomes AND cohort",
                "adults AND type 2 diabetes AND cardiovascular outcomes AND research",
            ],
            "The third query contains no recognizable evidence-limitation term",
        ),
    ],
)
def test_ollama_subtask_planner_rejects_invalid_query_composition(
    monkeypatch: pytest.MonkeyPatch,
    subtasks: list[str],
    error_message: str,
) -> None:
    generated_text = json.dumps(
        {
            "core_dimensions": {
                "population": "adults",
                "condition": "type 2 diabetes",
                "primary_outcome": "cardiovascular outcomes",
            },
            "subtasks": subtasks,
        }
    )

    monkeypatch.setattr(
        planning,
        "urlopen",
        lambda request, timeout: _mock_ollama_response(generated_text),
    )

    planner = OllamaSubtaskPlanner()

    question = "What cardiovascular outcomes are reported in adults with type 2 diabetes?"

    with pytest.raises(ValueError, match=error_message):
        planner(question)


def test_ollama_subtask_planner_handles_connection_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from urllib.error import URLError

    def raise_connection_error(request, timeout):
        raise URLError("Connection refused")

    monkeypatch.setattr(
        planning,
        "urlopen",
        raise_connection_error,
    )

    planner = OllamaSubtaskPlanner()

    with pytest.raises(
        RuntimeError,
        match="Unable to connect to the Ollama API",
    ):
        planner("A biomedical research question")


def test_ollama_evidence_analyzer_rejects_missing_pmids(
    monkeypatch,
) -> None:
    import json
    from io import BytesIO

    import pytest

    from multi_agent_biomedical_research_assistant import analysis

    retrieved_evidence = [
        {"pmid": "43151774", "title": "Study A", "abstract": "Evidence A"},
        {"pmid": "43109162", "title": "Study B", "abstract": "Evidence B"},
    ]

    generated_analysis = "Study A findings [PMID: 43151774]"

    monkeypatch.setattr(
        analysis,
        "urlopen",
        lambda request, timeout: BytesIO(
            json.dumps({"response": generated_analysis}).encode("utf-8")
        ),
    )

    analyzer = analysis.OllamaEvidenceAnalyzer()

    with pytest.raises(
        RuntimeError,
        match="Evidence analysis omitted retrieved PMID",
    ):
        analyzer("Research question", [], retrieved_evidence)


def test_ollama_evidence_analyzer_rejects_unknown_pmids(
    monkeypatch,
) -> None:
    import json
    from io import BytesIO

    import pytest

    from multi_agent_biomedical_research_assistant import analysis

    retrieved_evidence = [
        {"pmid": "43151774", "title": "Study A", "abstract": "Evidence A"},
    ]

    generated_analysis = "Study A findings [PMID: 43151774]\nUnsupported findings [PMID: 99999999]"

    monkeypatch.setattr(
        analysis,
        "urlopen",
        lambda request, timeout: BytesIO(
            json.dumps({"response": generated_analysis}).encode("utf-8")
        ),
    )

    analyzer = analysis.OllamaEvidenceAnalyzer()

    with pytest.raises(
        RuntimeError,
        match="Evidence analysis contains unknown PMID",
    ):
        analyzer("Research question", [], retrieved_evidence)


def test_ollama_evidence_analyzer_accepts_complete_pmid_coverage(
    monkeypatch,
) -> None:
    import json
    from io import BytesIO

    from multi_agent_biomedical_research_assistant import analysis

    retrieved_evidence = [
        {"pmid": "43151774", "title": "Study A", "abstract": "Evidence A"},
        {"pmid": "43109162", "title": "Study B", "abstract": "Evidence B"},
    ]

    generated_analysis = "Study A findings [PMID: 43151774]\nStudy B findings [PMID: 43109162]"

    monkeypatch.setattr(
        analysis,
        "urlopen",
        lambda request, timeout: BytesIO(
            json.dumps({"response": generated_analysis}).encode("utf-8")
        ),
    )

    analyzer = analysis.OllamaEvidenceAnalyzer()

    result = analyzer(
        "Research question",
        [],
        retrieved_evidence,
    )

    assert result == generated_analysis


@pytest.mark.parametrize("outcome", ["MACE", "cardiovascular outcomes"])
def test_fallback_planner_handles_rejected_model_plan(
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    question = "Among adults with cardiovascular conditions, what cardiovascular outcomes occur?"
    generated_text = json.dumps(
        {
            "core_dimensions": {
                "population": "adults",
                "condition": "cardiovascular conditions",
                "primary_outcome": outcome,
            },
            "subtasks": ["a AND cohort", "b AND cohort", "c AND cohort"],
        }
    )
    monkeypatch.setattr(
        planning,
        "urlopen",
        lambda request, timeout: _mock_ollama_response(generated_text),
    )

    queries = FallbackSubtaskPlanner(OllamaSubtaskPlanner())(question)

    assert len(queries) == 3
    assert all('"adults" AND "cardiovascular conditions"' in query for query in queries)
    assert not any('"MACE"' in query for query in queries)


def test_planner_strips_numbered_query_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    generated_text = json.dumps(
        {
            "core_dimensions": {
                "population": "adults",
                "condition": "type 2 diabetes",
                "primary_outcome": "cardiovascular outcomes",
            },
            "subtasks": [
                "query 1: (adults) AND MACE",
                "Query 2: (adults) AND cohort",
                "query 3: (adults) AND bias",
            ],
        }
    )
    monkeypatch.setattr(
        planning,
        "urlopen",
        lambda request, timeout: _mock_ollama_response(generated_text),
    )

    queries = OllamaSubtaskPlanner()(
        "What cardiovascular outcomes are reported in adults with type 2 diabetes?"
    )

    assert not any("query" in query.casefold() for query in queries)
