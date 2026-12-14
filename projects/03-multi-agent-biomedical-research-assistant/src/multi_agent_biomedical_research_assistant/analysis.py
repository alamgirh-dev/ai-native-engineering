import json
import re
from collections.abc import Callable
from typing import Any, Protocol
from urllib.error import URLError
from urllib.request import Request, urlopen

from multi_agent_biomedical_research_assistant.state import (
    BiomedicalResearchState,
)


class EvidenceAnalyzer(Protocol):
    """Interface for synthesizing retrieved biomedical evidence."""

    def __call__(
        self,
        question: str,
        subtasks: list[str],
        retrieved_evidence: list[dict[str, Any]],
    ) -> str:
        """Synthesize the supplied biomedical evidence."""
        ...


def normalize_pmid_markers(analysis: str) -> str:
    """Rewrite PMID variants the model emits into the [PMID: n] form."""
    analysis = re.sub(
        r"(?m)^(#{1,6}\s*)PMID:\s*(\d+)\s*$",
        r"\1[PMID: \2]",
        analysis,
    )
    analysis = re.sub(
        r"(?m)^[ \t]*(?:[-*+][ \t]+)?\*\*PMID(?::\*\*|\*\*:)[ \t]*(\d+)[ \t]*$",
        r"[PMID: \1]",
        analysis,
    )
    analysis = re.sub(
        r"(?m)^\|\s*(\d{5,})\s*\|",
        r"| [PMID: \1] |",
        analysis,
    )
    analysis = re.sub(
        r"(?m)^[ \t]*(?:[-*+][ \t]+)?\*\*PMID:[ \t]*(\d+)\*\*[ \t]*$",
        r"[PMID: \1]",
        analysis,
    )

    # Bare forms such as "Record 1: PMID 123" or "PMIDs 123 and 456".
    analysis = re.sub(
        r"(?<![\[\w])PMIDs?\b[ \t]*:?[ \t]*(\d{5,}(?:(?:[ \t]*,?[ \t]*and[ \t]+|[ \t]*,[ \t]*)\d{5,})*)",
        lambda match: " ".join(f"[PMID: {pmid}]" for pmid in re.findall(r"\d{5,}", match[1])),
        analysis,
    )

    return analysis


def remove_unknown_pmids(analysis: str, known_pmids: set[str]) -> str:
    """Delete sections and lines that cite PMIDs which were never retrieved."""
    pattern = re.compile(r"\[PMID:\s*(\d+)\s*\]")
    kept: list[str] = []

    for block in re.split(r"(?m)^(?=#)", analysis):
        cited = set(pattern.findall(block))

        # Whole blocks are dropped only for per-study headings (level 3 and deeper).
        if block.startswith("###") and cited and not cited & known_pmids:
            continue

        kept.extend(
            line
            for line in block.splitlines(keepends=True)
            if set(pattern.findall(line)) <= known_pmids
        )

    return "".join(kept).strip()


class OllamaEvidenceAnalyzer:
    """Synthesize biomedical evidence using a local Ollama model."""

    def __init__(
        self,
        model: str = "qwen3.5:2b-q4_K_M",
        timeout: float = 600.0,
        drop_unknown_pmids: bool = False,
    ) -> None:
        if not model.strip():
            raise ValueError("Ollama model name must not be empty.")

        if timeout <= 0:
            raise ValueError("Ollama timeout must be positive.")

        self.model = model
        self.timeout = timeout
        self.drop_unknown_pmids = drop_unknown_pmids

    def __call__(
        self,
        question: str,
        subtasks: list[str],
        retrieved_evidence: list[dict[str, Any]],
    ) -> str:
        if not retrieved_evidence:
            # A model asked to analyse nothing will invent studies.
            raise ValueError("No evidence was retrieved; refusing to run evidence analysis.")

        print(f"[Evidence Analysis Agent] Using Ollama model: {self.model}")

        prompt = (
            "You are the Evidence Analysis Agent in a biomedical research workflow.\n"
            "Analyze the supplied evidence strictly against the research question.\n"
            "The supplied records are the only permitted information source.\n\n"
            "Research question:\n"
            f"{question}\n\n"
            "Research subtasks:\n"
            f"{json.dumps(subtasks, ensure_ascii=False)}\n\n"
            "MANDATORY EVIDENCE AUDIT:\n"
            "1. Examine EVERY supplied evidence record individually.\n"
            "2. Create exactly one evidence audit entry for every supplied PMID.\n"
            "3. Include relevant, partially relevant, and irrelevant records.\n"
            "4. Never silently omit a supplied PMID.\n"
            "5. Use only the exact PMID identifiers provided in the records.\n\n"
            "For each evidence record report:\n"
            "- PMID\n"
            "- Relevance: directly relevant, partially relevant, or not relevant.\n"
            "- Population: exactly as described in the abstract.\n"
            "- Study design: only the design explicitly identified in the record.\n"
            "- Comparator: only when reported.\n"
            "- Cardiovascular outcomes: only those reported.\n"
            "- Numerical findings: preserve reported values when available.\n"
            "- Author-reported limitations: only limitations explicitly stated.\n\n"
            "STRICT SOURCE-GROUNDING RULES:\n"
            "1. Never invent study characteristics, results, or limitations.\n"
            "2. Never infer absence of placebo control, randomization, or "
            "a comparator unless the supplied record explicitly supports it.\n"
            "3. Never describe a review as an observational study or vice versa.\n"
            "4. Preserve obese and non-obese populations and subgroup distinctions.\n"
            "5. For mixed populations, explicitly identify the mixed population.\n"
            "6. Never claim that a subgroup was excluded when the record includes it.\n"
            "7. If a comparator, numerical result, or limitation is not stated, "
            "write 'Not reported in the supplied abstract'.\n"
            "8. Distinguish author-reported limitations from unsupported assumptions.\n"
            "9. Every study-specific factual statement must have its supporting "
            "citation in the form [PMID: <identifier>].\n"
            "10. Do not introduce outside knowledge or clinical recommendations.\n\n"
            "REQUIRED OUTPUT STRUCTURE:\n"
            "## Evidence-by-Evidence Audit\n"
            "Create one entry for every supplied PMID using all fields above.\n\n"
            "## Cross-Study Synthesis\n"
            "Synthesize only findings supported by the individual evidence audits.\n"
            "Compare study designs, populations, cardiovascular outcomes, "
            "and explicitly reported limitations.\n"
            "Identify disagreements and evidence gaps without inventing explanations.\n\n"
            "## Overall Findings\n"
            "Summarize the evidence strength and important uncertainty.\n"
            "Do not make clinical diagnoses or treatment recommendations.\n\n"
            "Supplied biomedical evidence:\n"
            f"{json.dumps(retrieved_evidence, ensure_ascii=False)}"
        )

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": True,
            "think": False,
            "options": {
                "num_ctx": 12288,
                "num_predict": 8192,
            },
        }

        request = Request(
            "http://127.0.0.1:11434/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        analysis_parts: list[str] = []
        stream_done = False
        stream_chunks = 0

        print(
            "\n[Evidence Analysis Agent] Streaming generation:\n",
            flush=True,
        )

        try:
            with urlopen(request, timeout=self.timeout) as response:
                for raw_line in response:
                    if not raw_line.strip():
                        continue

                    try:
                        chunk = json.loads(raw_line.decode("utf-8"))
                    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                        raise RuntimeError(
                            "Ollama returned invalid JSON in evidence-analysis stream."
                        ) from exc

                    if not isinstance(chunk, dict):
                        raise TypeError("Ollama returned an invalid streaming response object.")

                    if chunk.get("error"):
                        raise RuntimeError(f"Ollama evidence analysis failed: {chunk['error']}")

                    stream_chunks += 1

                    response_part = chunk.get("response", "")

                    if not isinstance(response_part, str):
                        raise TypeError("Ollama returned an invalid evidence-analysis chunk.")

                    if response_part:
                        analysis_parts.append(response_part)
                        print(response_part, end="", flush=True)

                    if chunk.get("done") is True:
                        stream_done = True

                        if chunk.get("done_reason") == "length":
                            raise RuntimeError(
                                "Evidence analysis reached the generation limit before completion."
                            )

        except (URLError, TimeoutError) as exc:
            raise RuntimeError("Ollama evidence analysis request failed.") from exc

        if analysis_parts:
            print(flush=True)

        analysis = "".join(analysis_parts).strip()

        if not analysis:
            raise RuntimeError("Ollama returned an empty evidence analysis.")

        if stream_chunks > 1 and not stream_done:
            raise RuntimeError("Ollama evidence-analysis stream ended before completion.")
        analysis = normalize_pmid_markers(analysis)

        expected_pmids = {
            str(article["pmid"])
            for article in retrieved_evidence
            if article.get("pmid") is not None
        }

        if self.drop_unknown_pmids:
            invented = set(re.findall(r"\[PMID:\s*(\d+)\s*\]", analysis)) - expected_pmids

            if invented:
                print(
                    "[Evidence Analysis Agent] Removed content citing invented PMID(s): "
                    f"{', '.join(sorted(invented))}"
                )
                analysis = remove_unknown_pmids(analysis, expected_pmids)

        reported_pmids = set(re.findall(r"\[PMID:\s*(\d+)\s*\]", analysis))

        missing_pmids = expected_pmids - reported_pmids
        unexpected_pmids = reported_pmids - expected_pmids

        if missing_pmids:
            raise RuntimeError(
                f"Evidence analysis omitted retrieved PMID(s): {', '.join(sorted(missing_pmids))}"
            )

        if unexpected_pmids:
            raise RuntimeError(
                f"Evidence analysis contains unknown PMID(s): {', '.join(sorted(unexpected_pmids))}"
            )

        return analysis


def create_evidence_analysis_node(
    analyzer: EvidenceAnalyzer,
) -> Callable[[BiomedicalResearchState], dict[str, object]]:
    """Create a LangGraph-compatible Evidence Analysis Agent node."""

    def evidence_analysis_node(
        state: BiomedicalResearchState,
    ) -> dict[str, object]:
        question = state.get("question", "").strip()

        if not question:
            raise ValueError("Research question is required for evidence analysis.")

        subtasks = state.get("subtasks", [])
        retrieved_evidence = state.get("retrieved_evidence", [])

        evidence_analysis = analyzer(
            question,
            subtasks,
            retrieved_evidence,
        )

        return {"evidence_analysis": evidence_analysis}

    return evidence_analysis_node
