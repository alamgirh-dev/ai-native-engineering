"""Wire the agents into one checkpointed, resumable research run."""

import os
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver

from multi_agent_biomedical_research_assistant.analysis import (
    OllamaEvidenceAnalyzer,
    create_evidence_analysis_node,
)
from multi_agent_biomedical_research_assistant.planning import (
    FallbackSubtaskPlanner,
    OllamaSubtaskPlanner,
    create_query_planning_node,
)
from multi_agent_biomedical_research_assistant.retrieval import (
    PubMedRetriever,
    create_retrieval_node,
)
from multi_agent_biomedical_research_assistant.summarization import (
    StructuredEvidenceSummarizer,
    create_summarization_node,
)
from multi_agent_biomedical_research_assistant.validation import (
    OllamaEvidenceValidator,
    create_validation_node,
)
from multi_agent_biomedical_research_assistant.workflow import (
    create_research_workflow,
)

DEFAULT_MODEL = "qwen3.5:2b-q4_K_M"
DEFAULT_CHECKPOINT_PATH = Path("artifacts") / "checkpoints.sqlite"


def configured_model() -> str:
    return os.environ.get("OLLAMA_MODEL", "").strip() or DEFAULT_MODEL


def build_workflow(model: str, checkpointer: Any | None = None, timeout: float = 2400.0):
    """Build the five-agent graph with live Ollama and PubMed clients."""
    planner = FallbackSubtaskPlanner(OllamaSubtaskPlanner(model=model, timeout=timeout))
    pubmed = PubMedRetriever(max_results_per_subtask=3, timeout=30.0, parallel_searches=True)
    question_seen: dict[str, str] = {}

    def plan(question: str) -> list[str]:
        question_seen["question"] = question
        return planner(question)

    def retrieve(subtasks: list[str]) -> list[dict[str, Any]]:
        evidence = pubmed(subtasks)

        if not evidence and "question" in question_seen:
            fallback = planner.template_queries(question_seen["question"])

            if fallback:
                print("[Retrieval Agent] No results; retrying with fallback query templates.")
                evidence = pubmed(fallback)

        if not evidence:
            # Fail here so that a resumed run repeats the search.
            raise RuntimeError("PubMed returned no abstracts for the planned queries.")

        print(f"[Retrieval Agent] Retrieved {len(evidence)} PubMed abstract(s).")
        return evidence

    return create_research_workflow(
        query_planning_node=create_query_planning_node(plan),
        retrieval_node=create_retrieval_node(retrieve),
        evidence_analysis_node=create_evidence_analysis_node(
            OllamaEvidenceAnalyzer(model=model, timeout=timeout, drop_unknown_pmids=True)
        ),
        validation_node=create_validation_node(
            OllamaEvidenceValidator(model=model, timeout=timeout)
        ),
        summarization_node=create_summarization_node(StructuredEvidenceSummarizer()),
        checkpointer=checkpointer,
    )


def run_research(
    run_id: str,
    question: str | None = None,
    model: str | None = None,
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
) -> dict[str, Any]:
    """Start a run, or continue the run with the same ID from its last checkpoint."""
    model = model or configured_model()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    config = {"configurable": {"thread_id": run_id}}
    error = None

    with SqliteSaver.from_conn_string(str(checkpoint_path)) as saver:
        graph = build_workflow(model, checkpointer=saver)
        saved = graph.get_state(config)
        saved_question = saved.values.get("question")

        if saved_question and question and question.strip() != saved_question:
            raise ValueError(f"Run {run_id} already exists with a different question.")

        if not saved_question and not (question and question.strip()):
            raise ValueError(f"No saved run {run_id}; a question is required.")

        try:
            # A run that stopped before retrieval finished starts again: the
            # retry queries need the planner's output from this process.
            if not saved_question or saved.next[:1] in (("query_planning",), ("retrieval",)):
                first = saved_question or question.strip()
                graph.invoke({"question": first, "workflow_trace": []}, config)
            elif saved.next:
                graph.invoke(None, config)
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"

        state = graph.get_state(config)

    values = dict(state.values)
    trace = list(values.get("workflow_trace", []))
    failed_agent = state.next[0] if error and state.next else None

    if error:
        trace.append({"agent": failed_agent, "status": "failed", "error": error})

    return {
        "run_id": run_id,
        "model": model,
        "status": "failed" if error else "completed",
        "failed_agent": failed_agent,
        "error": error,
        "workflow_trace": trace,
        "state": values,
    }
