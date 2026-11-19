import pytest
from pydantic import ValidationError
from app.models.evaluation import CaseEvaluationResult
from app.services.evaluation_metrics import (
    calculate_evaluation_metrics,
)


def test_calculates_evaluation_metrics() -> None:
    results = [
        CaseEvaluationResult(
            case_id="A",
            passed=True,
            completed=True,
            correct_tool_decisions=2,
            total_tool_decisions=2,
            decision_rounds=2,
            latency_ms=100,
        ),
        CaseEvaluationResult(
            case_id="B",
            passed=True,
            completed=False,
            correct_tool_decisions=0,
            total_tool_decisions=1,
            decision_rounds=1,
            latency_ms=10,
        ),
        CaseEvaluationResult(
            case_id="C",
            passed=False,
            completed=False,
            correct_tool_decisions=1,
            total_tool_decisions=2,
            decision_rounds=2,
            latency_ms=50,
        ),
        CaseEvaluationResult(
            case_id="D",
            passed=True,
            completed=True,
            correct_tool_decisions=1,
            total_tool_decisions=1,
            decision_rounds=1,
            latency_ms=40,
        ),
    ]

    metrics = calculate_evaluation_metrics(results)

    assert metrics.total_cases == 4
    assert metrics.passed_cases == 3
    assert metrics.scenario_pass_rate == pytest.approx(0.75)

    assert metrics.completed_cases == 2
    assert metrics.task_completion_rate == pytest.approx(0.50)

    assert metrics.correct_tool_decisions == 4
    assert metrics.total_tool_decisions == 6
    assert metrics.tool_selection_accuracy == pytest.approx(
        4 / 6
    )

    assert metrics.average_decision_rounds == pytest.approx(
        1.5
    )
    assert metrics.average_latency_ms == pytest.approx(50.0)


def test_reject_empty_resut() -> None:
    with pytest.raises(
        ValueError,
        match="评测结果不能为空",
    ):
        calculate_evaluation_metrics([])


def test_allow_result_with_no_tool_decision() -> None:
    results = [
        CaseEvaluationResult(
            case_id="A",
            passed=True,
            completed=True,
            correct_tool_decisions=0,
            total_tool_decisions=0,
            decision_rounds=2,
            latency_ms=100,
        ),
    ]
    metrics = calculate_evaluation_metrics(results)
    assert metrics.tool_selection_accuracy == 0.0


def test_reject_illegal_result() -> None:
    with pytest.raises(ValidationError):
        CaseEvaluationResult(
            case_id="A",
            passed=True,
            completed=True,
            correct_tool_decisions=2,
            total_tool_decisions=1,
            decision_rounds=2,
            latency_ms=100,
        ),


def test_calculates_execution_coverage() -> None:
    results = [
        CaseEvaluationResult(
            case_id="A",
            passed=True,
            completed=True,
            correct_tool_decisions=1,
            total_tool_decisions=1,
            decision_rounds=2,
            latency_ms=100,
        ),
        CaseEvaluationResult(
            case_id="B",
            passed=False,
            completed=False,
            correct_tool_decisions=0,
            total_tool_decisions=1,
            decision_rounds=1,
            latency_ms=50,
        ),
    ]

    metrics = calculate_evaluation_metrics(
        results,
        designed_cases=4,
    )

    assert metrics.total_cases == 2
    assert metrics.designed_cases == 4
    assert metrics.execution_coverage == pytest.approx(0.5)


def test_rejects_more_results_than_designed_cases() -> None:
    results = [
        CaseEvaluationResult(
            case_id="A",
            passed=True,
            completed=True,
            correct_tool_decisions=0,
            total_tool_decisions=0,
            decision_rounds=1,
            latency_ms=10,
        ),
        CaseEvaluationResult(
            case_id="B",
            passed=True,
            completed=True,
            correct_tool_decisions=0,
            total_tool_decisions=0,
            decision_rounds=1,
            latency_ms=10,
        ),
    ]

    with pytest.raises(
        ValueError,
        match="实际执行场景数不能超过设计场景数",
    ):
        calculate_evaluation_metrics(
            results,
            designed_cases=1,
        )
