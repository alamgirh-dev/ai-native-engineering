from multi_agent_biomedical_research_assistant.workflow import (
    create_research_workflow,
)


def test_research_workflow_hands_evidence_to_analysis() -> None:
    execution_order: list[str] = []

    question = "Type 2 diabetes and cardiovascular outcomes"

    subtasks = [
        "Find studies about type 2 diabetes.",
        "Identify reported cardiovascular outcomes.",
    ]

    evidence = [
        {
            "pmid": "12345678",
            "title": "Example biomedical study",
            "abstract": "Example evidence.",
            "source_url": "https://pubmed.ncbi.nlm.nih.gov/12345678/",
        }
    ]

    expected_analysis = "Cardiovascular outcomes reported in the supplied evidence."

    expected_validation = {
        "claim_checks": [
            {
                "claim": "Example biomedical claim.",
                "verdict": "supported",
                "source_quotes": [
                    {
                        "pmid": "12345678",
                        "quote": "Example evidence.",
                    }
                ],
                "reason": "Supported by the supplied abstract.",
            }
        ]
    }

    expected_summary = "- Example biomedical claim. [PMID: 12345678]"

    expected_final_answer = (
        f"# Final Research Answer\n\n## Evidence-supported findings\n\n{expected_summary}"
    )

    def query_planning_node(
        state: dict[str, object],
    ) -> dict[str, object]:
        execution_order.append("query_planning")
        assert state["question"] == question
        return {"subtasks": subtasks}

    def retrieval_node(
        state: dict[str, object],
    ) -> dict[str, object]:
        execution_order.append("retrieval")
        assert state["question"] == question
        assert state["subtasks"] == subtasks
        return {"retrieved_evidence": evidence}

    def evidence_analysis_node(
        state: dict[str, object],
    ) -> dict[str, object]:
        execution_order.append("evidence_analysis")
        assert state["question"] == question
        assert state["subtasks"] == subtasks
        assert state["retrieved_evidence"] == evidence
        return {"evidence_analysis": expected_analysis}

    def validation_node(
        state: dict[str, object],
    ) -> dict[str, object]:
        execution_order.append("validation")
        assert state["evidence_analysis"] == expected_analysis
        assert state["retrieved_evidence"] == evidence
        return {"validation_result": expected_validation}

    def summarization_node(
        state: dict[str, object],
    ) -> dict[str, object]:
        execution_order.append("summarization")
        assert state["question"] == question
        assert state["validation_result"] == expected_validation
        return {
            "summary": expected_summary,
            "final_answer": expected_final_answer,
        }

    workflow = create_research_workflow(
        query_planning_node=query_planning_node,
        retrieval_node=retrieval_node,
        evidence_analysis_node=evidence_analysis_node,
        validation_node=validation_node,
        summarization_node=summarization_node,
    )

    result = workflow.invoke(
        {
            "question": question,
        }
    )

    assert execution_order == [
        "query_planning",
        "retrieval",
        "evidence_analysis",
        "validation",
        "summarization",
    ]

    assert result["question"] == question
    assert result["subtasks"] == subtasks
    assert result["retrieved_evidence"] == evidence
    assert result["evidence_analysis"] == expected_analysis
    assert result["validation_result"] == expected_validation
    assert result["summary"] == expected_summary
    assert result["final_answer"] == expected_final_answer

    assert result["workflow_trace"] == [
        {
            "agent": "query_planning",
            "status": "completed",
        },
        {
            "agent": "retrieval",
            "status": "completed",
        },
        {
            "agent": "evidence_analysis",
            "status": "completed",
        },
        {
            "agent": "validation",
            "status": "completed",
        },
        {
            "agent": "summarization",
            "status": "completed",
        },
    ]
