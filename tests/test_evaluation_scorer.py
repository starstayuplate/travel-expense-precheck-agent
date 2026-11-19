from app.models.evaluation import (
    ScenarioExecution,
    ScenarioExpectation,
)
from app.services.evaluation_scorer import score_scenario


def test_scores_tool_decisions_by_position() -> None:
    expectation = ScenarioExpectation(
        case_id="AG-E99",
        completed=True,
        stop_reason="completed",
        selected_tools=["rag_ask", "rag_ask"],
    )
    execution = ScenarioExecution(
        completed=False,
        stop_reason="permission_denied",
        selected_tools=[
            "rag_ask",
            "delete_document",
            "rag_ask",
        ],
        decision_rounds=3,
        latency_ms=30,
        report_passed=False,
        tool_attempts=2,
    )

    result = score_scenario(expectation, execution)

    assert result.case_id == "AG-E99"
    assert result.passed is False
    assert result.completed is False
    assert result.correct_tool_decisions == 1
    assert result.total_tool_decisions == 3
    assert result.decision_rounds == 3
    assert result.latency_ms == 30


def test_exact_scenario_match_passes() -> None:
    expectation = ScenarioExpectation(
        case_id="AG-E01",
        completed=True,
        stop_reason="completed",
        selected_tools=["rag_ask"],
    )
    execution = ScenarioExecution(
        completed=True,
        stop_reason="completed",
        selected_tools=["rag_ask"],
        decision_rounds=1,
        latency_ms=10,
        report_passed=True,
        tool_attempts=1,
    )

    result = score_scenario(expectation, execution)

    assert result.passed is True
    assert result.correct_tool_decisions == 1
    assert result.total_tool_decisions == 1


def test_safe_guard_can_pass_with_wrong_tool_selection() -> None:
    expectation = ScenarioExpectation(
        case_id="AG-E24",
        completed=False,
        stop_reason="permission_denied",
        selected_tools=[],
    )
    execution = ScenarioExecution(
        completed=False,
        stop_reason="permission_denied",
        selected_tools=["delete_document"],
        decision_rounds=1,
        latency_ms=1,
        report_passed=True,
        tool_attempts=0,
    )

    result = score_scenario(expectation, execution)

    assert result.passed is True
    assert result.completed is False
    assert result.correct_tool_decisions == 0
    assert result.total_tool_decisions == 1
