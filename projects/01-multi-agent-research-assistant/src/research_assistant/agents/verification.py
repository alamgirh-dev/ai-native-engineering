
"""Evidence-grounded Verification Agent."""

import json

from research_assistant.llm.provider import create_chat_model
from research_assistant.schemas.state import (
    AnalysisResult,
    EvidenceRecord,
    ReviewDecision,
)


async def verify_analysis(
    analysis: AnalysisResult,
    evidence: list[EvidenceRecord],
) -> ReviewDecision:
    """Verify analysis findings against the collected research evidence."""

    if not evidence:
        return ReviewDecision(
            sufficient=False,
            needs_more_research=True,
            gaps=["No research evidence is available for verification."],
            contradictions=[],
            feedback="Verification cannot proceed without research evidence.",
            recommended_next_tasks=[],
        )

    evidence_by_id = {
        item.evidence_id: item
        for item in evidence
    }

    for finding in analysis.findings:
        if not finding.supporting_evidence_ids:
            raise ValueError(
                f"Finding '{finding.finding_id}' has no supporting evidence."
            )

        unknown_ids = (
            set(finding.supporting_evidence_ids)
            - set(evidence_by_id)
        )

        if unknown_ids:
            raise ValueError(
                f"Finding '{finding.finding_id}' references "
                f"unknown evidence IDs: {sorted(unknown_ids)}"
            )

    analysis_data = analysis.model_dump(mode="json")
    evidence_data = [
        item.model_dump(mode="json")
        for item in evidence
    ]

    prompt = f"""
You are the Verification Agent in a four-agent research system.

Your responsibility is to verify the Analysis Agent's findings
against the supplied research evidence.

VERIFICATION RULES:
1. Check every finding against its supporting evidence.
2. Identify claims that are unsupported or only partially supported.
3. Identify contradictions between evidence sources.
4. Do not assume that a claim is correct merely because it has an evidence ID.
5. Do not invent facts, sources, or evidence.
6. Recommend follow-up research when important gaps remain.
7. Mark the research sufficient only when the findings are adequately
   supported and no important unresolved gaps remain.
8. Keep feedback concise and evidence-grounded.

Return a structured ReviewDecision.
For recommended_next_tasks, create tasks only when additional research
is genuinely needed. Do not create tasks just to fill the list.

ANALYSIS:
{json.dumps(analysis_data, ensure_ascii=False, indent=2)}

AVAILABLE RESEARCH EVIDENCE:
{json.dumps(evidence_data, ensure_ascii=False, indent=2)}
"""

    model = create_chat_model()
    structured_model = model.with_structured_output(ReviewDecision)

    response = await structured_model.ainvoke(prompt)

    return ReviewDecision.model_validate(response)
