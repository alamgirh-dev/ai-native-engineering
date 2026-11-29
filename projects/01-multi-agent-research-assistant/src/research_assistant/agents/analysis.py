
"""Evidence-grounded Analysis Agent."""

import json

from research_assistant.llm.provider import create_chat_model
from research_assistant.schemas.state import (
    AnalysisResult,
    EvidenceRecord,
)


async def analyze_evidence(
    evidence: list[EvidenceRecord],
) -> AnalysisResult:
    """Analyze collected research evidence and validate finding references."""

    if not evidence:
        return AnalysisResult(
            summary="No research evidence is available for analysis.",
            findings=[],
            limitations=[
                "Analysis could not be performed because no evidence was collected."
            ],
        )

    evidence_data = [
        item.model_dump(mode="json")
        for item in evidence
    ]

    available_evidence_ids = {
        item.evidence_id for item in evidence
    }

    prompt = f"""
You are the Analysis Agent in a four-agent research system.

Your responsibility is to analyze the supplied research evidence.

RULES:
1. Use only the supplied evidence.
2. Do not invent facts, statistics, sources, or citations.
3. Every finding MUST reference at least one supporting evidence_id.
4. Use ONLY evidence_id values from the AVAILABLE EVIDENCE IDs list.
5. Copy evidence_id values exactly as provided.
6. Do not create, modify, or guess evidence IDs.
7. Do not treat unsupported claims as established facts.
8. Explain important patterns, relationships, and differences.
9. Mention uncertainty and limitations where appropriate.
10. If no reliable finding can be supported, return an empty findings list.
11. Return a concise, structured analysis.

AVAILABLE EVIDENCE IDs:
{json.dumps(sorted(available_evidence_ids), ensure_ascii=False)}

RESEARCH EVIDENCE:
{json.dumps(evidence_data, ensure_ascii=False, indent=2)}
"""

    model = create_chat_model()
    structured_model = model.with_structured_output(AnalysisResult)

    response = await structured_model.ainvoke(prompt)
    result = AnalysisResult.model_validate(response)

    valid_findings = []
    validation_limitations = []

    for finding in result.findings:
        if not finding.supporting_evidence_ids:
            validation_limitations.append(
                f"Finding '{finding.finding_id}' was excluded because "
                "it has no supporting evidence."
            )
            continue

        unknown_ids = (
            set(finding.supporting_evidence_ids)
            - available_evidence_ids
        )

        if unknown_ids:
            validation_limitations.append(
                f"Finding '{finding.finding_id}' was excluded because "
                f"it references unknown evidence IDs: {sorted(unknown_ids)}"
            )
            continue

        valid_findings.append(finding)

    return AnalysisResult(
        summary=result.summary,
        findings=valid_findings,
        limitations=list(
            dict.fromkeys(
                result.limitations + validation_limitations
            )
        ),
    )
