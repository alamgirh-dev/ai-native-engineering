import copy
import json
from pathlib import Path
from typing import Any

import pytest

from ai_evaluation_reliability_observability.answer_evaluation_dataset import (
    AnswerEvaluationDatasetError,
    load_answer_evaluation_dataset,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = PROJECT_ROOT / "data" / "evaluation" / "rag_test_cases.json"

RETRIEVAL_FIXTURE_PATH = PROJECT_ROOT / "data" / "evaluation" / "retrieval_results_baseline.json"

ANSWER_FIXTURE_PATH = PROJECT_ROOT / "data" / "evaluation" / "answer_results_baseline.json"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> Path:
    path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )
    return path


def _prepare_inputs(
    tmp_path: Path,
    *,
    dataset_payload: Any | None = None,
    retrieval_fixture: Any | None = None,
    answer_fixture: Any | None = None,
) -> tuple[Path, Path, Path]:
    dataset = copy.deepcopy(
        dataset_payload if dataset_payload is not None else _load_json(DATASET_PATH)
    )

    retrieval = copy.deepcopy(
        retrieval_fixture if retrieval_fixture is not None else _load_json(RETRIEVAL_FIXTURE_PATH)
    )

    answers = copy.deepcopy(
        answer_fixture if answer_fixture is not None else _load_json(ANSWER_FIXTURE_PATH)
    )

    dataset_path = _write_json(tmp_path / "dataset.json", dataset)
    retrieval_path = _write_json(tmp_path / "retrieval.json", retrieval)
    answer_path = _write_json(tmp_path / "answers.json", answers)

    return dataset_path, retrieval_path, answer_path


def _run_loader(
    tmp_path: Path,
    *,
    dataset_payload: Any | None = None,
    retrieval_fixture: Any | None = None,
    answer_fixture: Any | None = None,
) -> dict[str, Any]:
    dataset_path, retrieval_path, answer_path = _prepare_inputs(
        tmp_path,
        dataset_payload=dataset_payload,
        retrieval_fixture=retrieval_fixture,
        answer_fixture=answer_fixture,
    )

    return load_answer_evaluation_dataset(
        dataset_path=dataset_path,
        retrieval_fixture_path=retrieval_path,
        answer_fixture_path=answer_path,
    )


def test_loads_valid_answer_evaluation_dataset(
    tmp_path: Path,
) -> None:
    result = _run_loader(tmp_path)

    assert result["dataset_id"] == "phase5-rag-baseline-v1"
    assert result["dataset_version"] == "1.0.0"
    assert result["data_origin"] == "synthetic"
    assert len(result["case_results"]) == 4

    assert result["retrieval_fixture"]["fixture_id"] == "phase5-retrieval-baseline-v1"
    assert result["answer_fixture"]["fixture_id"] == "phase5-answer-baseline-v1"


def test_assembles_retrieved_contexts_in_retrieval_order(
    tmp_path: Path,
) -> None:
    result = _run_loader(tmp_path)

    cases = {case["case_id"]: case for case in result["case_results"]}

    assert cases["RAG-001"]["retrieved_contexts"] == [
        {
            "document_id": "DOC-001",
            "text": (
                "Northstar Archive Service schedules routine maintenance "
                "every Sunday from 02:00 to 03:00 UTC."
            ),
        },
        {
            "document_id": "DOC-002",
            "text": (
                "Each Northstar Archive Service search result includes "
                "the source document ID and a matching text excerpt."
            ),
        },
        {
            "document_id": "DOC-004",
            "text": (
                "Northstar Archive Service stores archived files in encrypted "
                "storage. Export requests may be submitted by authorized operators."
            ),
        },
    ]


def test_preserves_expected_and_actual_answer_evidence(
    tmp_path: Path,
) -> None:
    result = _run_loader(tmp_path)

    cases = {case["case_id"]: case for case in result["case_results"]}

    case = cases["RAG-002"]

    assert case["question"]
    assert case["reference_answer"]
    assert case["expected_behavior"] == "answer"
    assert case["actual_behavior"] == "answer"
    assert case["expected_citation_document_ids"] == [
        "DOC-002",
        "DOC-003",
    ]
    assert case["actual_citation_document_ids"] == [
        "DOC-002",
        "DOC-003",
    ]


def test_preserves_abstention_case(
    tmp_path: Path,
) -> None:
    result = _run_loader(tmp_path)

    abstention_case = next(case for case in result["case_results"] if case["case_id"] == "RAG-004")

    assert abstention_case["expected_behavior"] == "abstain"
    assert abstention_case["actual_behavior"] == "abstain"
    assert abstention_case["expected_citation_document_ids"] == []
    assert abstention_case["actual_citation_document_ids"] == []
    assert abstention_case["retrieved_contexts"] == []


def test_preserves_fixture_limitations(
    tmp_path: Path,
) -> None:
    result = _run_loader(tmp_path)

    assert result["limitations"]["dataset"]
    assert result["limitations"]["retrieval_fixture"]
    assert result["limitations"]["answer_fixture"]


def test_wraps_invalid_dataset_error(
    tmp_path: Path,
) -> None:
    dataset_payload, retrieval, answers = _prepare_inputs(tmp_path)

    dataset_payload.write_text(
        "{ invalid json",
        encoding="utf-8",
    )

    with pytest.raises(
        AnswerEvaluationDatasetError,
        match="Invalid evaluation dataset",
    ):
        load_answer_evaluation_dataset(
            dataset_path=dataset_payload,
            retrieval_fixture_path=retrieval,
            answer_fixture_path=answers,
        )


def test_rejects_invalid_retrieval_fixture_json(
    tmp_path: Path,
) -> None:
    _, retrieval, answers = _prepare_inputs(tmp_path)

    retrieval.write_text(
        "{ invalid json",
        encoding="utf-8",
    )

    with pytest.raises(
        AnswerEvaluationDatasetError,
        match="Invalid JSON in retrieval fixture",
    ):
        load_answer_evaluation_dataset(
            DATASET_PATH,
            retrieval,
            answers,
        )


@pytest.mark.parametrize(
    "fixture_name",
    ["retrieval", "answer"],
)
def test_rejects_non_object_fixture(
    tmp_path: Path,
    fixture_name: str,
) -> None:
    if fixture_name == "retrieval":
        _, retrieval, answers = _prepare_inputs(
            tmp_path,
            retrieval_fixture=[],
        )
    else:
        _, retrieval, answers = _prepare_inputs(
            tmp_path,
            answer_fixture=[],
        )

    with pytest.raises(
        AnswerEvaluationDatasetError,
        match="must contain a JSON object",
    ):
        load_answer_evaluation_dataset(
            DATASET_PATH,
            retrieval,
            answers,
        )


@pytest.mark.parametrize(
    ("fixture_name", "field", "value", "message"),
    [
        ("retrieval", "dataset_id", "unknown-dataset", "dataset_id does not match"),
        ("answer", "dataset_version", "99.0.0", "dataset_version does not match"),
    ],
)
def test_rejects_fixture_identity_mismatch(
    tmp_path: Path,
    fixture_name: str,
    field: str,
    value: str,
    message: str,
) -> None:
    fixture = _load_json(
        RETRIEVAL_FIXTURE_PATH if fixture_name == "retrieval" else ANSWER_FIXTURE_PATH
    )
    fixture[field] = value

    with pytest.raises(
        AnswerEvaluationDatasetError,
        match=message,
    ):
        if fixture_name == "retrieval":
            _run_loader(tmp_path, retrieval_fixture=fixture)
        else:
            _run_loader(tmp_path, answer_fixture=fixture)


@pytest.mark.parametrize(
    "fixture_name",
    ["retrieval", "answer"],
)
def test_rejects_non_synthetic_fixture(
    tmp_path: Path,
    fixture_name: str,
) -> None:
    fixture = _load_json(
        RETRIEVAL_FIXTURE_PATH if fixture_name == "retrieval" else ANSWER_FIXTURE_PATH
    )
    fixture["data_origin"] = "external"

    with pytest.raises(
        AnswerEvaluationDatasetError,
        match="must use synthetic data",
    ):
        if fixture_name == "retrieval":
            _run_loader(tmp_path, retrieval_fixture=fixture)
        else:
            _run_loader(tmp_path, answer_fixture=fixture)


@pytest.mark.parametrize(
    "fixture_name",
    ["retrieval", "answer"],
)
def test_rejects_missing_fixture_fields(
    tmp_path: Path,
    fixture_name: str,
) -> None:
    fixture = _load_json(
        RETRIEVAL_FIXTURE_PATH if fixture_name == "retrieval" else ANSWER_FIXTURE_PATH
    )
    del fixture["fixture_version"]

    with pytest.raises(
        AnswerEvaluationDatasetError,
        match="missing required fields",
    ):
        if fixture_name == "retrieval":
            _run_loader(tmp_path, retrieval_fixture=fixture)
        else:
            _run_loader(tmp_path, answer_fixture=fixture)


@pytest.mark.parametrize(
    "fixture_name",
    ["retrieval", "answer"],
)
def test_rejects_missing_case(
    tmp_path: Path,
    fixture_name: str,
) -> None:
    fixture = _load_json(
        RETRIEVAL_FIXTURE_PATH if fixture_name == "retrieval" else ANSWER_FIXTURE_PATH
    )

    mapping_key = (
        "retrieval_results_by_case" if fixture_name == "retrieval" else "answer_results_by_case"
    )
    del fixture[mapping_key]["RAG-004"]

    with pytest.raises(
        AnswerEvaluationDatasetError,
        match="case coverage mismatch",
    ):
        if fixture_name == "retrieval":
            _run_loader(tmp_path, retrieval_fixture=fixture)
        else:
            _run_loader(tmp_path, answer_fixture=fixture)


@pytest.mark.parametrize(
    "fixture_name",
    ["retrieval", "answer"],
)
def test_rejects_unknown_case(
    tmp_path: Path,
    fixture_name: str,
) -> None:
    fixture = _load_json(
        RETRIEVAL_FIXTURE_PATH if fixture_name == "retrieval" else ANSWER_FIXTURE_PATH
    )

    mapping_key = (
        "retrieval_results_by_case" if fixture_name == "retrieval" else "answer_results_by_case"
    )

    fixture[mapping_key]["RAG-UNKNOWN"] = (
        [] if fixture_name == "retrieval" else copy.deepcopy(fixture[mapping_key]["RAG-001"])
    )

    with pytest.raises(
        AnswerEvaluationDatasetError,
        match="case coverage mismatch",
    ):
        if fixture_name == "retrieval":
            _run_loader(tmp_path, retrieval_fixture=fixture)
        else:
            _run_loader(tmp_path, answer_fixture=fixture)


@pytest.mark.parametrize(
    "fixture_name",
    ["retrieval", "answer"],
)
def test_rejects_non_object_case_mapping(
    tmp_path: Path,
    fixture_name: str,
) -> None:
    if fixture_name == "retrieval":
        with pytest.raises(
            AnswerEvaluationDatasetError,
            match="retrieval_results_by_case must be a JSON object",
        ):
            _run_loader(
                tmp_path,
                retrieval_fixture={
                    **_load_json(RETRIEVAL_FIXTURE_PATH),
                    "retrieval_results_by_case": [],
                },
            )
    else:
        with pytest.raises(
            AnswerEvaluationDatasetError,
            match="answer_results_by_case must be a JSON object",
        ):
            _run_loader(
                tmp_path,
                answer_fixture={
                    **_load_json(ANSWER_FIXTURE_PATH),
                    "answer_results_by_case": [],
                },
            )


def test_rejects_unknown_retrieved_document(
    tmp_path: Path,
) -> None:
    fixture = _load_json(RETRIEVAL_FIXTURE_PATH)
    fixture["retrieval_results_by_case"]["RAG-001"] = ["DOC-UNKNOWN"]

    with pytest.raises(
        AnswerEvaluationDatasetError,
        match="unknown retrieved document IDs",
    ):
        _run_loader(
            tmp_path,
            retrieval_fixture=fixture,
        )


@pytest.mark.parametrize(
    "configuration",
    [
        [],
        {"k": 0, "description": "Invalid"},
        {"k": -1, "description": "Invalid"},
        {"k": True, "description": "Invalid"},
        {"k": 1.5, "description": "Invalid"},
        {"k": 3},
    ],
)
def test_rejects_invalid_retrieval_configuration(
    tmp_path: Path,
    configuration: Any,
) -> None:
    fixture = _load_json(RETRIEVAL_FIXTURE_PATH)
    fixture["retrieval_configuration"] = configuration

    with pytest.raises(AnswerEvaluationDatasetError):
        _run_loader(
            tmp_path,
            retrieval_fixture=fixture,
        )


def test_rejects_non_object_answer_case(
    tmp_path: Path,
) -> None:
    fixture = _load_json(ANSWER_FIXTURE_PATH)
    fixture["answer_results_by_case"]["RAG-001"] = []

    with pytest.raises(
        AnswerEvaluationDatasetError,
        match="must be a JSON object",
    ):
        _run_loader(
            tmp_path,
            answer_fixture=fixture,
        )


def test_rejects_missing_answer_result_field(
    tmp_path: Path,
) -> None:
    fixture = _load_json(ANSWER_FIXTURE_PATH)
    del fixture["answer_results_by_case"]["RAG-001"]["generated_answer"]

    with pytest.raises(
        AnswerEvaluationDatasetError,
        match="answer result is missing fields",
    ):
        _run_loader(
            tmp_path,
            answer_fixture=fixture,
        )


def test_rejects_non_string_generated_answer(
    tmp_path: Path,
) -> None:
    fixture = _load_json(ANSWER_FIXTURE_PATH)
    fixture["answer_results_by_case"]["RAG-001"]["generated_answer"] = []

    with pytest.raises(
        AnswerEvaluationDatasetError,
        match="generated_answer must be a string",
    ):
        _run_loader(
            tmp_path,
            answer_fixture=fixture,
        )


def test_rejects_invalid_answer_behavior(
    tmp_path: Path,
) -> None:
    fixture = _load_json(ANSWER_FIXTURE_PATH)
    fixture["answer_results_by_case"]["RAG-001"]["answer_behavior"] = "unknown"

    with pytest.raises(
        AnswerEvaluationDatasetError,
        match="answer_behavior",
    ):
        _run_loader(
            tmp_path,
            answer_fixture=fixture,
        )


def test_rejects_unhashable_answer_behavior(
    tmp_path: Path,
) -> None:
    fixture = _load_json(ANSWER_FIXTURE_PATH)
    fixture["answer_results_by_case"]["RAG-001"]["answer_behavior"] = ["answer"]

    with pytest.raises(AnswerEvaluationDatasetError):
        _run_loader(
            tmp_path,
            answer_fixture=fixture,
        )


@pytest.mark.parametrize(
    "citations",
    [
        "DOC-001",
        [""],
    ],
)
def test_rejects_invalid_actual_citation_structure(
    tmp_path: Path,
    citations: Any,
) -> None:
    fixture = _load_json(ANSWER_FIXTURE_PATH)
    fixture["answer_results_by_case"]["RAG-001"]["citation_document_ids"] = citations

    with pytest.raises(AnswerEvaluationDatasetError):
        _run_loader(
            tmp_path,
            answer_fixture=fixture,
        )


def test_preserves_duplicate_fixture_citations_separately_from_answer_citations(
    tmp_path: Path,
) -> None:
    fixture = _load_json(ANSWER_FIXTURE_PATH)
    fixture["answer_results_by_case"]["RAG-001"]["citation_document_ids"] = [
        "DOC-UNKNOWN",
        "DOC-UNKNOWN",
    ]

    result = _run_loader(
        tmp_path,
        answer_fixture=fixture,
    )

    case = result["case_results"][0]

    assert case["fixture_citation_document_ids"] == [
        "DOC-UNKNOWN",
        "DOC-UNKNOWN",
    ]
    assert case["actual_citation_document_ids"] == ["DOC-001"]
