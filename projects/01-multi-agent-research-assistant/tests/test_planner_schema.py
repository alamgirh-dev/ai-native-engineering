
import pytest
from pydantic import ValidationError

from research_assistant.schemas.state import ResearchPlan


def test_valid_research_plan_is_created():
    plan = ResearchPlan(
        planning_summary="Research the architecture of multi-agent AI systems.",
        tasks=[
            {
                "task_id": "task_001",
                "topic": "Agent orchestration",
                "instructions": "Investigate agent orchestration patterns.",
                "expected_output": "A summary of orchestration patterns.",
                "priority": 5,
            },
            {
                "task_id": "task_002",
                "topic": "State management",
                "instructions": "Investigate shared state management.",
                "expected_output": "A summary of state management approaches.",
                "priority": 4,
            },
        ],
    )

    assert len(plan.tasks) == 2
    assert plan.tasks[0].task_id == "task_001"


def test_research_plan_rejects_empty_tasks():
    with pytest.raises(ValidationError):
        ResearchPlan(
            planning_summary="An empty research plan.",
            tasks=[],
        )


def test_research_plan_rejects_duplicate_task_ids():
    task = {
        "task_id": "task_001",
        "topic": "Agent orchestration",
        "instructions": "Investigate orchestration.",
        "expected_output": "An orchestration summary.",
        "priority": 5,
    }

    with pytest.raises(ValidationError):
        ResearchPlan(
            planning_summary="A plan with duplicate task IDs.",
            tasks=[task, task],
        )
