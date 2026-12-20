from unittest.mock import patch

import pytest

from backend.agents.query_planner import plan_research_question


def test_plan_research_question_uses_selected_model() -> None:
    expected = "1. Search epidemiological evidence."

    with patch(
        "backend.agents.query_planner.generate",
        return_value=expected,
    ) as mocked_generate:
        result = plan_research_question(
            "What is the relationship between sleep duration "
            "and type 2 diabetes risk in adults?"
        )

    assert result == expected
    mocked_generate.assert_called_once()

    kwargs = mocked_generate.call_args.kwargs

    assert kwargs["base_url"] == "http://127.0.0.1:11434"
    assert kwargs["model"] == "granite3.3:2b"
    assert kwargs["timeout_seconds"] == 120


def test_plan_research_question_uses_neutral_instructions() -> None:
    with patch(
        "backend.agents.query_planner.generate",
        return_value="Research subtasks",
    ) as mocked_generate:
        plan_research_question("Sleep duration and diabetes risk")

    prompt = mocked_generate.call_args.args[0]

    assert "biomedical literature query planner" in prompt.lower()
    assert "Do not answer the research question" in prompt
    assert "non-overlapping" in prompt
    assert "Do not assume an association" in prompt


@pytest.mark.parametrize("question", ["", " ", "\n", "\t"])
def test_plan_research_question_rejects_empty_input(
    question: str,
) -> None:
    with (
        patch("backend.agents.query_planner.generate") as mocked_generate,
        pytest.raises(
            ValueError,
            match="Research question must not be empty",
        ),
    ):
        plan_research_question(question)

    mocked_generate.assert_not_called()
