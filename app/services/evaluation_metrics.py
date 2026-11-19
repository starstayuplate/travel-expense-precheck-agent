from app.models.evaluation import (
    CaseEvaluationResult,
    EvaluationMetrics,
)


def calculate_evaluation_metrics(
    results: list[CaseEvaluationResult],
    designed_cases: int | None = None,
) -> EvaluationMetrics:
    if not results:
        raise ValueError("评测结果不能为空")
    total_cases = len(results)

    if designed_cases is None:
        designed_cases = total_cases

    if total_cases > designed_cases:
        raise ValueError(
            "实际执行场景数不能超过设计场景数"
        )

    execution_coverage = total_cases / designed_cases

    passed_cases = sum(result.passed for result in results)
    completed_cases = sum(result.completed for result in results)
    correct_tool_decisions = sum(result.correct_tool_decisions for result in results)
    total_tool_decisions = sum(result.total_tool_decisions for result in results)
    decision_rounds = sum(result.decision_rounds for result in results)
    latency_ms = sum(result.latency_ms for result in results)

    scenario_pass_rate = passed_cases / total_cases

    task_completion_rate = completed_cases / total_cases
    if total_tool_decisions == 0:
        tool_selection_accuracy = 0.0
    else:
        tool_selection_accuracy = correct_tool_decisions / total_tool_decisions

    average_decision_rounds = decision_rounds / total_cases

    average_latency_ms = latency_ms / total_cases

    return EvaluationMetrics(
        total_cases=total_cases,
        passed_cases=passed_cases,
        scenario_pass_rate=scenario_pass_rate,
        completed_cases=completed_cases,
        task_completion_rate=task_completion_rate,
        correct_tool_decisions=correct_tool_decisions,
        total_tool_decisions=total_tool_decisions,
        tool_selection_accuracy=tool_selection_accuracy,
        average_decision_rounds=average_decision_rounds,
        average_latency_ms=average_latency_ms,
        designed_cases=designed_cases,
        execution_coverage=execution_coverage,
    )
