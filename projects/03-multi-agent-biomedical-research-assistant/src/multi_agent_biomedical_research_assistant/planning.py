import json
import re
from collections.abc import Callable
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from multi_agent_biomedical_research_assistant.state import (
    BiomedicalResearchState,
)


class SubtaskPlanner(Protocol):
    """Interface for converting a research question into subtasks."""

    def __call__(self, question: str) -> list[str]:
        """Return the subtasks derived from the question."""
        ...


class OllamaSubtaskPlanner:
    """Generate biomedical research subtasks using a local Ollama model."""

    def __init__(
        self,
        model: str = "qwen3.5:2b-q4_K_M",
        base_url: str = "http://localhost:11434",
        timeout: int = 180,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def __call__(self, question: str) -> list[str]:
        print(f"[Query Planning Agent] Using Ollama model: {self.model}")
        prompt = f"""
You are a biomedical PubMed query planner.

Create exactly 3 distinct PubMed search queries.

First identify these exact phrases from the research question:
- population
- condition
- primary_outcome

Copy each phrase exactly as written in the question.

Every query MUST contain all three phrases.

Create these queries:

1. Primary outcome search:
   Include direct outcome terms and their relevant synonyms.

2. Study design search:
   Preserve the same population, condition and outcome.
   Add relevant terms such as cohort, randomized controlled trial,
   systematic review, or meta-analysis.

3. Evidence limitations search:
   Preserve the same population, condition and outcome.
   Add relevant terms such as limitations, bias, confounding,
   heterogeneity, or follow-up.

For cardiovascular outcomes, relevant outcome terms may include:
MACE, heart failure, stroke, and myocardial infarction.

Rules:
- Use PubMed Boolean operators AND and OR.
- Use parentheses for alternative terms.
- Use readable biomedical terms.
- Never replace spaces with underscores.
- Do not omit the primary outcome from any query.
- Do not return duplicate or generic queries.

Return JSON only using this exact structure:
{{
  "core_dimensions": {{
    "population": "...",
    "condition": "...",
    "primary_outcome": "..."
  }},
  "subtasks": [
    "query 1",
    "query 2",
    "query 3"
  ]
}}

Research question:
{question}
"""
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "think": False,
            "options": {
                "temperature": 0,
                "num_predict": 1024,
                "num_ctx": 2048,
            },
        }

        request = Request(
            url=f"{self.base_url}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama API returned HTTP {exc.code}: {error_body}") from exc
        except (URLError, TimeoutError) as exc:
            raise RuntimeError("Unable to connect to the Ollama API.") from exc

        generated_text = result.get("response", "")

        try:
            parsed = json.loads(generated_text)
        except json.JSONDecodeError as exc:
            raise ValueError("Ollama returned invalid JSON.") from exc

        if not isinstance(parsed, dict):
            raise TypeError("Ollama returned an invalid response structure.")

        def normalize_text(value: str) -> str:
            return " ".join(value.casefold().replace("_", " ").split())

        core_dimensions = parsed.get("core_dimensions")
        self.last_core_dimensions = core_dimensions

        if not isinstance(core_dimensions, dict):
            raise TypeError("Ollama returned no valid core dimensions.")

        normalized_question = normalize_text(question)
        normalized_dimensions = {}

        for key in ("population", "condition", "primary_outcome"):
            phrase = core_dimensions.get(key)

            if not isinstance(phrase, str) or not phrase.strip():
                raise ValueError(f"Ollama returned an invalid {key} dimension.")

            normalized_phrase = normalize_text(phrase)

            if normalized_phrase not in normalized_question:
                raise ValueError(f"Ollama returned a {key} not found in the research question.")

            normalized_dimensions[key] = normalized_phrase

        subtasks = parsed.get("subtasks")

        if not isinstance(subtasks, list) or len(subtasks) != 3:
            raise ValueError("Ollama must return exactly three research queries.")

        if any(not isinstance(task, str) or not task.strip() for task in subtasks):
            raise ValueError("Ollama returned an invalid subtask.")

        query_labels = (
            "primary outcome search:",
            "study design search:",
            "evidence limitations search:",
        )

        query_bodies = []

        for task in subtasks:
            query = re.sub(r"(?i)^query\s*\d+\s*:\s*", "", task.strip())

            for label in query_labels:
                if query.casefold().startswith(label):
                    query = query[len(label) :].strip()
                    break

            if not query:
                raise ValueError("Ollama returned an invalid subtask.")

            query_bodies.append(query)

        normalized_bodies = [normalize_text(query) for query in query_bodies]

        if len(set(normalized_bodies)) != len(normalized_bodies):
            raise ValueError("Ollama returned duplicate research queries.")

        for query in normalized_bodies:
            padded_query = f" {query} "

            if " and " not in padded_query and " or " not in padded_query:
                raise ValueError("A generated query has no PubMed Boolean operator.")

        study_design_terms = (
            "cohort",
            "randomized controlled trial",
            "systematic review",
            "meta-analysis",
            "observational study",
            "cross-sectional",
            "case-control",
            "clinical trial",
        )

        if not any(term in normalized_bodies[1] for term in study_design_terms):
            raise ValueError("The second query contains no recognizable study-design term.")

        limitation_terms = (
            "limitation",
            "bias",
            "confounding",
            "heterogeneity",
            "follow-up",
            "certainty",
        )

        if not any(term in normalized_bodies[2] for term in limitation_terms):
            raise ValueError("The third query contains no recognizable evidence-limitation term.")

        core_query = " AND ".join(
            f'"{core_dimensions[key].strip()}"'
            for key in (
                "population",
                "condition",
                "primary_outcome",
            )
        )

        prepared_subtasks = [f"({core_query}) AND ({query})" for query in query_bodies]

        normalized_subtasks = [normalize_text(query) for query in prepared_subtasks]

        for query in normalized_subtasks:
            if not all(phrase in query for phrase in normalized_dimensions.values()):
                raise ValueError("A generated query omitted a core research dimension.")

        return prepared_subtasks


class FallbackSubtaskPlanner:
    """Use fixed PubMed query templates when the model's plan is rejected.

    Small local models often miscopy phrases or omit required terms. Only the
    model's phrases that really occur in the question are kept.
    """

    OUTCOMES = '(MACE OR "heart failure" OR stroke OR "myocardial infarction")'
    DESIGNS = '(cohort OR "randomized controlled trial" OR "systematic review" OR "meta-analysis")'
    LIMITATIONS = "(limitation OR bias OR confounding OR heterogeneity OR follow-up)"

    def __init__(self, planner: OllamaSubtaskPlanner) -> None:
        self.planner = planner

    def __call__(self, question: str) -> list[str]:
        self.planner.last_core_dimensions = None

        try:
            return self.planner(question)
        except (ValueError, TypeError) as exc:
            queries = self.template_queries(question)

            if not queries:
                raise

            print(f"[Query Planning Agent] Model plan rejected: {exc}")
            print("[Query Planning Agent] Using fallback query templates.")

            return queries

    def template_queries(self, question: str) -> list[str]:
        """Build fixed queries from the model's phrases found in the question."""
        dimensions = self.planner.last_core_dimensions
        normalized_question = " ".join(question.casefold().split())

        if not isinstance(dimensions, dict) or "cardiovascular" not in normalized_question:
            return []

        phrases = [
            value.strip()
            for value in dimensions.values()
            if isinstance(value, str)
            and value.strip()
            and " ".join(value.casefold().split()) in normalized_question
        ]

        if len(phrases) < 2:
            return []

        # "cardiovascular outcomes" is covered by the outcome terms; requiring
        # the literal phrase as well would exclude most matching abstracts.
        core = " AND ".join(
            f'"{phrase}"' for phrase in phrases if phrase.casefold() != "cardiovascular outcomes"
        )
        base = f"({core}) AND {self.OUTCOMES}"

        return [base, f"{base} AND {self.DESIGNS}", f"{base} AND {self.LIMITATIONS}"]


def create_query_planning_node(
    planner: SubtaskPlanner,
) -> Callable[[BiomedicalResearchState], dict[str, Any]]:
    """Create a LangGraph-compatible Query Planning Agent node."""

    def query_planning_node(
        state: BiomedicalResearchState,
    ) -> dict[str, Any]:
        question = state.get("question", "").strip()

        if not question:
            raise ValueError("The research question must not be empty.")

        subtasks = planner(question)

        if not subtasks or any(not task.strip() for task in subtasks):
            raise ValueError("The planner must return non-empty subtasks.")

        return {"subtasks": subtasks}

    return query_planning_node
