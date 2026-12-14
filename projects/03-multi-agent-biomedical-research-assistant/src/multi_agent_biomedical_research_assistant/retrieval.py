import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from multi_agent_biomedical_research_assistant.state import (
    BiomedicalResearchState,
)


class Retriever(Protocol):
    """Interface for retrieving biomedical evidence from research subtasks."""

    def __call__(self, subtasks: list[str]) -> list[dict[str, Any]]:
        """Return evidence relevant to the supplied subtasks."""
        ...


def create_retrieval_node(
    retriever: Retriever,
) -> Callable[[BiomedicalResearchState], dict[str, object]]:
    """Create a LangGraph-compatible Retrieval Agent node."""

    def retrieval_node(
        state: BiomedicalResearchState,
    ) -> dict[str, object]:
        subtasks = state.get("subtasks", [])

        if not subtasks or any(not task.strip() for task in subtasks):
            raise ValueError("The retrieval agent requires non-empty subtasks.")

        retrieved_evidence = retriever(subtasks)

        return {"retrieved_evidence": retrieved_evidence}

    return retrieval_node


class PubMedRetriever:
    """Retrieve biomedical abstracts from the public PubMed database."""

    BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

    def __init__(
        self,
        max_results_per_subtask: int,
        timeout: float,
        parallel_searches: bool = False,
    ) -> None:
        if max_results_per_subtask <= 0:
            raise ValueError("max_results_per_subtask must be positive.")

        if timeout <= 0:
            raise ValueError("timeout must be positive.")

        self.max_results_per_subtask = max_results_per_subtask
        self.timeout = timeout
        self.parallel_searches = parallel_searches

    def __call__(self, subtasks: list[str]) -> list[dict[str, Any]]:
        if not subtasks or any(not task.strip() for task in subtasks):
            raise ValueError("PubMed retrieval requires non-empty subtasks.")

        pmids: list[str] = []
        seen_pmids: set[str] = set()

        queries = [subtask.strip() for subtask in subtasks]

        # The searches are independent network calls; results keep query order.
        if self.parallel_searches:
            with ThreadPoolExecutor(max_workers=3) as executor:
                found = list(executor.map(self._search_pmids, queries))
        else:
            found = [self._search_pmids(query) for query in queries]

        for query_pmids in found:
            for pmid in query_pmids:
                if pmid not in seen_pmids:
                    seen_pmids.add(pmid)
                    pmids.append(pmid)

        if not pmids:
            return []

        return self._fetch_abstracts(pmids)

    def _request(self, endpoint: str, params: dict[str, str]) -> bytes:
        query_string = urlencode(params)
        request = Request(
            f"{self.BASE_URL}/{endpoint}?{query_string}",
            headers={"Accept": "application/xml"},
        )

        for attempt in range(3):
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    return response.read()
            except HTTPError as exc:
                # NCBI limits request rate (429) and has transient 5xx errors.
                if attempt < 2 and (exc.code == 429 or exc.code >= 500):
                    time.sleep(attempt + 1)
                    continue

                raise RuntimeError(f"PubMed {endpoint} request failed.") from exc
            except (URLError, TimeoutError) as exc:
                raise RuntimeError(f"PubMed {endpoint} request failed.") from exc

        raise AssertionError("unreachable")

    @staticmethod
    def _parse_xml(payload: bytes) -> ET.Element:
        try:
            return ET.fromstring(payload)
        except ET.ParseError as exc:
            raise ValueError("PubMed returned malformed XML.") from exc

    def _search_pmids(self, query: str) -> list[str]:
        payload = self._request(
            "esearch.fcgi",
            {
                "db": "pubmed",
                "term": query,
                "retmode": "xml",
                "retmax": str(self.max_results_per_subtask),
            },
        )

        root = self._parse_xml(payload)

        return [
            element.text.strip()
            for element in root.findall("./IdList/Id")
            if element.text and element.text.strip()
        ]

    def _fetch_abstracts(
        self,
        pmids: list[str],
    ) -> list[dict[str, Any]]:
        payload = self._request(
            "efetch.fcgi",
            {
                "db": "pubmed",
                "id": ",".join(pmids),
                "retmode": "xml",
            },
        )

        root = self._parse_xml(payload)
        evidence: list[dict[str, Any]] = []

        for article in root.findall(".//PubmedArticle"):
            citation = article.find("./MedlineCitation")

            if citation is None:
                continue

            pmid_element = citation.find("./PMID")
            article_element = citation.find("./Article")

            if pmid_element is None or article_element is None:
                continue

            title_element = article_element.find("./ArticleTitle")
            abstract_element = article_element.find("./Abstract")

            if title_element is None or abstract_element is None:
                continue

            pmid = (pmid_element.text or "").strip()
            title = "".join(title_element.itertext()).strip()

            abstract_parts = [
                "".join(element.itertext()).strip()
                for element in abstract_element.findall("./AbstractText")
            ]
            abstract = "\n".join(part for part in abstract_parts if part)

            if not pmid or not title or not abstract:
                continue

            evidence.append(
                {
                    "pmid": pmid,
                    "title": title,
                    "abstract": abstract,
                    "source_url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                }
            )

        return evidence
