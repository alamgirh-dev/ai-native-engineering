from io import BytesIO
from unittest.mock import Mock
from urllib.error import URLError
from urllib.parse import parse_qs, urlparse

import pytest

from multi_agent_biomedical_research_assistant import retrieval
from multi_agent_biomedical_research_assistant.retrieval import (
    PubMedRetriever,
    create_retrieval_node,
)


def test_retrieval_node_returns_retrieved_evidence() -> None:
    subtasks = [
        "Identify relevant cardiovascular studies.",
        "Extract reported cardiovascular outcomes.",
    ]
    evidence = [
        {"pmid": "12345678", "title": "Study of cardiovascular outcomes"},
    ]
    retriever = Mock(return_value=evidence)

    node = create_retrieval_node(retriever)

    result = node({"subtasks": subtasks})

    retriever.assert_called_once_with(subtasks)
    assert result == {"retrieved_evidence": evidence}


def test_retrieval_node_rejects_empty_subtasks() -> None:
    retriever = Mock()
    node = create_retrieval_node(retriever)

    with pytest.raises(ValueError, match="requires non-empty subtasks"):
        node({"subtasks": []})

    retriever.assert_not_called()


def test_retrieval_node_rejects_blank_subtask() -> None:
    retriever = Mock()
    node = create_retrieval_node(retriever)

    with pytest.raises(ValueError, match="requires non-empty subtasks"):
        node({"subtasks": ["Valid subtask", "   "]})

    retriever.assert_not_called()


def test_retrieval_node_accepts_no_retrieved_evidence() -> None:
    subtasks = ["Find relevant biomedical evidence."]
    retriever = Mock(return_value=[])
    node = create_retrieval_node(retriever)

    result = node({"subtasks": subtasks})

    retriever.assert_called_once_with(subtasks)
    assert result == {"retrieved_evidence": []}


def _pubmed_article_xml(
    pmid: str,
    title: str,
    abstract_sections: list[str],
) -> str:
    abstract_xml = "".join(
        f"<AbstractText>{section}</AbstractText>" for section in abstract_sections
    )

    return (
        "<PubmedArticle>"
        "<MedlineCitation>"
        f"<PMID>{pmid}</PMID>"
        "<Article>"
        f"<ArticleTitle>{title}</ArticleTitle>"
        f"<Abstract>{abstract_xml}</Abstract>"
        "</Article>"
        "</MedlineCitation>"
        "</PubmedArticle>"
    )


def test_pubmed_retriever_searches_subtasks_and_deduplicates_pmids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    search_responses = {
        "cardiovascular study": (
            "<eSearchResult><IdList><Id>111</Id><Id>222</Id></IdList></eSearchResult>"
        ),
        "cardiovascular outcomes": (
            "<eSearchResult><IdList><Id>222</Id><Id>333</Id></IdList></eSearchResult>"
        ),
    }

    fetch_xml = (
        "<PubmedArticleSet>"
        + _pubmed_article_xml(
            "111",
            "Cardiovascular study",
            ["First abstract section.", "Second abstract section."],
        )
        + _pubmed_article_xml(
            "222",
            "Cardiovascular outcomes",
            ["Evidence from the second study."],
        )
        + _pubmed_article_xml(
            "333",
            "Another cardiovascular study",
            ["Evidence from the third study."],
        )
        + "</PubmedArticleSet>"
    )

    captured_requests: list[tuple[str, int | float, dict[str, list[str]]]] = []

    def fake_urlopen(request, timeout):
        parsed_url = urlparse(request.full_url)
        params = parse_qs(parsed_url.query)

        captured_requests.append((parsed_url.path, timeout, params))

        if parsed_url.path.endswith("esearch.fcgi"):
            query = params["term"][0]
            return BytesIO(search_responses[query].encode("utf-8"))

        if parsed_url.path.endswith("efetch.fcgi"):
            return BytesIO(fetch_xml.encode("utf-8"))

        raise AssertionError(f"Unexpected PubMed endpoint: {request.full_url}")

    monkeypatch.setattr(retrieval, "urlopen", fake_urlopen)

    retriever = PubMedRetriever(
        max_results_per_subtask=2,
        timeout=15,
    )

    result = retriever(
        [
            "cardiovascular study",
            "cardiovascular outcomes",
        ]
    )

    assert [item["pmid"] for item in result] == [
        "111",
        "222",
        "333",
    ]

    assert result == [
        {
            "pmid": "111",
            "title": "Cardiovascular study",
            "abstract": "First abstract section.\nSecond abstract section.",
            "source_url": "https://pubmed.ncbi.nlm.nih.gov/111/",
        },
        {
            "pmid": "222",
            "title": "Cardiovascular outcomes",
            "abstract": "Evidence from the second study.",
            "source_url": "https://pubmed.ncbi.nlm.nih.gov/222/",
        },
        {
            "pmid": "333",
            "title": "Another cardiovascular study",
            "abstract": "Evidence from the third study.",
            "source_url": "https://pubmed.ncbi.nlm.nih.gov/333/",
        },
    ]

    assert len(captured_requests) == 3

    search_requests = captured_requests[:2]
    fetch_request = captured_requests[2]

    assert [request[2]["term"][0] for request in search_requests] == [
        "cardiovascular study",
        "cardiovascular outcomes",
    ]

    assert all(request[2]["retmax"] == ["2"] for request in search_requests)

    assert all(request[2]["db"] == ["pubmed"] for request in search_requests)

    assert fetch_request[0].endswith("efetch.fcgi")
    assert fetch_request[2]["id"] == ["111,222,333"]

    assert all(timeout == 15 for _, timeout, _ in captured_requests)


def test_pubmed_retriever_returns_empty_when_search_finds_no_pmids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[str] = []

    def fake_urlopen(request, timeout):
        requests.append(request.full_url)
        return BytesIO(b"<eSearchResult><IdList /></eSearchResult>")

    monkeypatch.setattr(retrieval, "urlopen", fake_urlopen)

    retriever = PubMedRetriever(
        max_results_per_subtask=5,
        timeout=10,
    )

    result = retriever(["No matching biomedical evidence"])

    assert result == []
    assert len(requests) == 1

    parsed_request = urlparse(requests[0])
    request_params = parse_qs(parsed_request.query)

    assert parsed_request.path.endswith("esearch.fcgi")
    assert request_params["db"] == ["pubmed"]
    assert request_params["term"] == ["No matching biomedical evidence"]
    assert request_params["retmode"] == ["xml"]
    assert request_params["retmax"] == ["5"]


def test_pubmed_retriever_skips_articles_without_abstract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fetch_xml = (
        "<PubmedArticleSet>"
        "<PubmedArticle>"
        "<MedlineCitation>"
        "<PMID>444</PMID>"
        "<Article>"
        "<ArticleTitle>Study without abstract</ArticleTitle>"
        "</Article>"
        "</MedlineCitation>"
        "</PubmedArticle>"
        "</PubmedArticleSet>"
    )

    def fake_urlopen(request, timeout):
        if request.full_url.split("?")[0].endswith("esearch.fcgi"):
            return BytesIO(b"<eSearchResult><IdList><Id>444</Id></IdList></eSearchResult>")

        return BytesIO(fetch_xml.encode("utf-8"))

    monkeypatch.setattr(retrieval, "urlopen", fake_urlopen)

    retriever = PubMedRetriever(
        max_results_per_subtask=5,
        timeout=10,
    )

    assert retriever(["Find biomedical evidence"]) == []


def test_pubmed_retriever_rejects_malformed_xml(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        retrieval,
        "urlopen",
        lambda request, timeout: BytesIO(b"<eSearchResult>"),
    )

    retriever = PubMedRetriever(
        max_results_per_subtask=5,
        timeout=10,
    )

    with pytest.raises(ValueError, match="malformed XML"):
        retriever(["Find biomedical evidence"])


def test_pubmed_retriever_handles_network_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_connection_error(request, timeout):
        raise URLError("Connection refused")

    monkeypatch.setattr(
        retrieval,
        "urlopen",
        raise_connection_error,
    )

    retriever = PubMedRetriever(
        max_results_per_subtask=5,
        timeout=10,
    )

    with pytest.raises(
        RuntimeError,
        match="PubMed esearch.fcgi request failed",
    ):
        retriever(["Find biomedical evidence"])


def test_pubmed_retriever_rejects_empty_subtasks() -> None:
    retriever = PubMedRetriever(
        max_results_per_subtask=5,
        timeout=10,
    )

    with pytest.raises(
        ValueError,
        match="PubMed retrieval requires non-empty subtasks",
    ):
        retriever([])


@pytest.mark.parametrize(
    ("max_results", "timeout"),
    [
        (0, 10),
        (-1, 10),
        (5, 0),
        (5, -1),
    ],
)
def test_pubmed_retriever_rejects_invalid_configuration(
    max_results: int,
    timeout: float,
) -> None:
    with pytest.raises(ValueError):
        PubMedRetriever(
            max_results_per_subtask=max_results,
            timeout=timeout,
        )
