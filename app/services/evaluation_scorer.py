from app.models.evaluation import (
    CaseEvaluationResult,
    ScenarioExecution,
    ScenarioExpectation,
)


def score_scenario(
    expectation: ScenarioExpectation,
    execution: ScenarioExecution,
) -> CaseEvaluationResult:
    correct_tool_decisions = sum(
        expected_tool == actual_tool
        for expected_tool, actual_tool in zip(
            expectation.selected_tools,
            execution.selected_tools,
        )
    )

    total_tool_decisions = max(
        len(expectation.selected_tools),
        len(execution.selected_tools),
    )

    passed = (
        execution.completed == expectation.completed
        and execution.stop_reason == expectation.stop_reason
        and execution.report_passed
    )

    return CaseEvaluationResult(
        case_id=expectation.case_id,
        passed=passed,
        completed=execution.completed,
        correct_tool_decisions=correct_tool_decisions,
        total_tool_decisions=total_tool_decisions,
        decision_rounds=execution.decision_rounds,
        latency_ms=execution.latency_ms,
        stop_reason=execution.stop_reason,
        tool_attempts=execution.tool_attempts,
    )
