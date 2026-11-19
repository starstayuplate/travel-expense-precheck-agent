"""Bounded controlled-Agent loop over the Precheck one-step kernel."""

from collections.abc import Awaitable, Callable
from inspect import isawaitable

from app.models.tool_action import ToolAction
from app.models.travel_precheck_loop import (
    ControlledPrecheckRunResult,
    LoopGuardOutcome,
    PrecheckDecisionContext,
    PrecheckLoopBudget,
    PrecheckLoopStopReason,
    PrecheckLoopTraceEvent,
    SafePrecheckToolName,
)
from app.models.travel_precheck_state import TravelPrecheckState
from app.services.travel_precheck_execution import (
    TravelPrecheckExecutionKernel,
)


PrecheckDecisionProvider = Callable[
    [PrecheckDecisionContext],
    ToolAction | Awaitable[ToolAction],
]
_SAFE_TOOL_NAMES = {
    "policy_lookup",
    "check_materials",
    "calculate_reimbursement",
    "create_draft",
    "get_operation_status",
}


def _safe_tool_name(tool_name: str) -> SafePrecheckToolName:
    if tool_name in _SAFE_TOOL_NAMES:
        return tool_name  # type: ignore[return-value]
    return "unapproved_tool"


def _build_context(
    state: TravelPrecheckState,
    *,
    decision_round: int,
    decisions: int,
    tool_executions: int,
    budget: PrecheckLoopBudget,
) -> PrecheckDecisionContext:
    return PrecheckDecisionContext(
        task_id=state.task_id,
        goal=state.goal,
        phase=state.phase,
        state_version=state.state_version,
        decision_round=decision_round,
        remaining_decisions=budget.max_decisions - decisions,
        remaining_tool_executions=(
            budget.max_tool_executions - tool_executions
        ),
        policy_execution_status=(
            state.policy_result.execution_status
            if state.policy_result is not None
            else None
        ),
        material_status=(
            state.material_result.status
            if state.material_result is not None
            else None
        ),
        adjustment_required=(
            state.calculation_result.adjustment_required
            if state.calculation_result is not None
            else False
        ),
        adjustment_confirmed=state.adjustment_confirmed,
        has_operation_id=state.operation_id is not None,
        create_response_timed_out=state.create_response_timed_out,
        operation_status=(
            state.operation_status_result.status
            if state.operation_status_result is not None
            else None
        ),
        pending_user_fields=state.pending_user_fields,
    )


def _stop_reason_for_state(
    state: TravelPrecheckState,
) -> PrecheckLoopStopReason | None:
    if state.stop_reason == "awaiting_user_input":
        return "awaiting_user_input"
    if state.stop_reason is not None:
        return "business_terminal"
    return None


def _result(
    *,
    state: TravelPrecheckState,
    stop_reason: PrecheckLoopStopReason,
    decisions: int,
    tool_executions: int,
    rejected_candidates: int,
    trace: list[PrecheckLoopTraceEvent],
) -> ControlledPrecheckRunResult:
    return ControlledPrecheckRunResult(
        state=state,
        loop_stop_reason=stop_reason,
        decision_rounds=decisions,
        tool_executions=tool_executions,
        rejected_candidates=rejected_candidates,
        trace_events=tuple(trace),
    )


async def run_controlled_precheck_loop(
    state: TravelPrecheckState,
    *,
    decide: PrecheckDecisionProvider,
    kernel: TravelPrecheckExecutionKernel,
    budget: PrecheckLoopBudget = PrecheckLoopBudget(),
) -> ControlledPrecheckRunResult:
    """Let a provider propose tools while the kernel owns every effect."""

    current = state
    decisions = 0
    tool_executions = 0
    rejected_candidates = 0
    trace: list[PrecheckLoopTraceEvent] = []

    while True:
        state_stop = _stop_reason_for_state(current)
        if state_stop is not None:
            return _result(
                state=current,
                stop_reason=state_stop,
                decisions=decisions,
                tool_executions=tool_executions,
                rejected_candidates=rejected_candidates,
                trace=trace,
            )
        if decisions >= budget.max_decisions:
            return _result(
                state=current,
                stop_reason="decision_limit",
                decisions=decisions,
                tool_executions=tool_executions,
                rejected_candidates=rejected_candidates,
                trace=trace,
            )
        if tool_executions >= budget.max_tool_executions:
            return _result(
                state=current,
                stop_reason="tool_step_limit",
                decisions=decisions,
                tool_executions=tool_executions,
                rejected_candidates=rejected_candidates,
                trace=trace,
            )

        context = _build_context(
            current,
            decision_round=decisions + 1,
            decisions=decisions,
            tool_executions=tool_executions,
            budget=budget,
        )
        candidate = decide(context)
        if isawaitable(candidate):
            candidate = await candidate
        if not isinstance(candidate, ToolAction):
            raise TypeError("决策器必须返回ToolAction")

        before = current
        step = kernel.execute_one(current, candidate)
        decisions += 1
        if step.tool_executed:
            tool_executions += 1
        else:
            rejected_candidates += 1
        current = step.state
        guard_outcome: LoopGuardOutcome = (
            "allowed" if step.guard.allowed else step.guard.error
        )  # type: ignore[assignment]
        trace.append(
            PrecheckLoopTraceEvent(
                sequence=len(trace) + 1,
                tool_name=_safe_tool_name(candidate.tool_name),
                guard_outcome=guard_outcome,
                tool_executed=step.tool_executed,
                phase_before=before.phase,
                phase_after=current.phase,
                state_version_before=before.state_version,
                state_version_after=current.state_version,
            )
        )

        state_stop = _stop_reason_for_state(current)
        if state_stop is not None:
            continue
        if (
            not step.guard.allowed
            and rejected_candidates >= budget.max_rejected_candidates
        ):
            return _result(
                state=current,
                stop_reason="rejection_limit",
                decisions=decisions,
                tool_executions=tool_executions,
                rejected_candidates=rejected_candidates,
                trace=trace,
            )
