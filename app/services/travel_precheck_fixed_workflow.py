"""Fair deterministic baseline using the same Precheck execution kernel."""

from app.models.tool_action import ToolAction
from app.models.travel_precheck_loop import PrecheckLoopTraceEvent
from app.models.travel_precheck_state import (
    PrecheckPhase,
    TravelPrecheckState,
)
from app.models.travel_precheck_workflow import (
    FixedPrecheckRunResult,
    FixedWorkflowBudget,
    FixedWorkflowStopReason,
)
from app.services.travel_precheck_execution import (
    TravelPrecheckExecutionKernel,
)


_ACTION_BY_PHASE: dict[PrecheckPhase, str] = {
    "policy_lookup": "policy_lookup",
    "materials_check": "check_materials",
    "calculation": "calculate_reimbursement",
    "draft_creation": "create_draft",
    "operation_status_check": "get_operation_status",
}


def _state_stop_reason(
    state: TravelPrecheckState,
) -> FixedWorkflowStopReason | None:
    if state.stop_reason == "awaiting_user_input":
        return "awaiting_user_input"
    if state.stop_reason is not None:
        return "business_terminal"
    return None


def _result(
    *,
    state: TravelPrecheckState,
    stop_reason: FixedWorkflowStopReason,
    trace: list[PrecheckLoopTraceEvent],
) -> FixedPrecheckRunResult:
    return FixedPrecheckRunResult(
        state=state,
        workflow_stop_reason=stop_reason,
        tool_executions=len(trace),
        trace_events=tuple(trace),
    )


def run_fixed_precheck_workflow(
    state: TravelPrecheckState,
    *,
    kernel: TravelPrecheckExecutionKernel,
    budget: FixedWorkflowBudget = FixedWorkflowBudget(),
) -> FixedPrecheckRunResult:
    """Select the one phase-mapped tool without any decision-provider call."""

    current = state
    trace: list[PrecheckLoopTraceEvent] = []
    while True:
        state_stop = _state_stop_reason(current)
        if state_stop is not None:
            return _result(
                state=current,
                stop_reason=state_stop,
                trace=trace,
            )
        if len(trace) >= budget.max_tool_executions:
            return _result(
                state=current,
                stop_reason="tool_step_limit",
                trace=trace,
            )

        tool_name = _ACTION_BY_PHASE.get(current.phase)
        if tool_name is None:
            raise RuntimeError(
                f"固定Workflow没有为阶段{current.phase}配置动作"
            )
        before = current
        step = kernel.execute_one(
            current,
            ToolAction(tool_name=tool_name),
        )
        if not step.guard.allowed or not step.tool_executed:
            raise RuntimeError(
                "固定Workflow动作被守卫拒绝："
                f"{tool_name}/{step.guard.reason_code}"
            )
        current = step.state
        trace.append(
            PrecheckLoopTraceEvent(
                sequence=len(trace) + 1,
                tool_name=tool_name,
                guard_outcome="allowed",
                tool_executed=True,
                phase_before=before.phase,
                phase_after=current.phase,
                state_version_before=before.state_version,
                state_version_after=current.state_version,
            )
        )
