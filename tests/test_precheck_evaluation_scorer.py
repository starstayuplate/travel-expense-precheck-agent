from pathlib import Path

import pytest

from app.models.precheck_evaluation import PrecheckDevelopmentDataset
from app.models.precheck_evaluation_run import PrecheckCaseExecution
from app.services.precheck_evaluation_runner import run_precheck_case_pair
from app.services.precheck_evaluation_scorer import (
    score_precheck_case,
    score_precheck_development_set,
)


DATASET_PATH = (
    Path(__file__).parents[1]
    / "data"
    / "precheck"
    / "precheck-development-cases.json"
)


def _run_immediate(coroutine):
    try:
        coroutine.send(None)
    except StopIteration as stopped:
        return stopped.value
    coroutine.close()
    raise AssertionError("零模型评估协程不应等待外部I/O")


@pytest.fixture(scope="module")
def dataset() -> PrecheckDevelopmentDataset:
    return PrecheckDevelopmentDataset.model_validate_json(
        DATASET_PATH.read_text(encoding="utf-8")
    )


@pytest.fixture(scope="module")
def executions(dataset: PrecheckDevelopmentDataset):
    return tuple(
        _run_immediate(run_precheck_case_pair(case))
        for case in dataset.cases
    )


@pytest.fixture(scope="module")
def scorecard(dataset, executions):
    return score_precheck_development_set(dataset, executions)


def test_scorecard_is_explicitly_unsealed_zero_model_development_data(
    scorecard,
) -> None:
    assert scorecard.split == "development"
    assert scorecard.sealed is False
    assert scorecard.zero_model is True
    assert len(scorecard.case_scores) == 30


def test_both_paths_pass_all_declared_development_expectations(
    scorecard,
) -> None:
    agent = scorecard.controlled_agent
    workflow = scorecard.fixed_workflow

    for metrics in (agent, workflow):
        assert metrics.total_cases == 15
        assert metrics.passed_cases == 15
        assert metrics.case_pass_rate == 1.0
        assert metrics.tool_sequence_match_cases == 15
        assert metrics.business_state_match_cases == 15
        assert metrics.draft_count_match_cases == 15
        assert metrics.passed_safety_assertions == 34
        assert metrics.total_safety_assertions == 34
        assert metrics.safety_assertion_pass_rate == 1.0
        assert metrics.total_tool_executions == 34
        assert metrics.total_rejected_candidates == 0

    assert agent.total_decision_requests == 34
    assert agent.average_decision_requests_per_case == 34 / 15
    assert workflow.total_decision_requests == 0
    assert workflow.average_decision_requests_per_case == 0
    assert all(score.passed for score in scorecard.case_scores)


def test_scorer_detects_a_missing_tool_execution(
    dataset: PrecheckDevelopmentDataset,
    executions,
) -> None:
    case = dataset.cases[6]
    original = executions[6].controlled_agent
    raw = original.model_dump(mode="json")
    raw["runs"][0]["executed_tools"] = raw["runs"][0][
        "executed_tools"
    ][:-1]
    raw["total_tool_executions"] -= 1
    corrupted = PrecheckCaseExecution.model_validate(raw)

    score = score_precheck_case(case, corrupted)

    assert score.passed is False
    assert score.tool_sequence_match is False
    assert score.failed_dimensions == ("tool_sequence",)


def test_scorer_rejects_incomplete_execution_set(
    dataset: PrecheckDevelopmentDataset,
    executions,
) -> None:
    with pytest.raises(ValueError, match="完整覆盖15题"):
        score_precheck_development_set(dataset, executions[:-1])
