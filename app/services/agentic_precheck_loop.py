"""Bounded controlled-Agent loop for multi-work-item travel precheck."""

from collections.abc import Awaitable, Callable
from inspect import isawaitable

from app.models.agentic_precheck_action import (
    CandidateActionSet,
    CandidateSelection,
    PrecheckCandidateAction,
)
from app.models.agentic_precheck_state import AgenticPrecheckState
from app.models.agentic_precheck_trace import (
    AgenticLoopStopReason,
    AgenticPrecheckDecisionContext,
    AgenticPrecheckLoopBudget,
    AgenticPrecheckLoopUsage,
    AgenticPrecheckTraceEvent,
    AgenticTraceCandidate,
    AgenticWorkItemDecisionSummary,
    ControlledAgenticPrecheckRunResult,
    WorkItemPolicyLookupUsage,
)
from app.services.agentic_precheck_candidates import (
    enumerate_agentic_precheck_candidates,
)
from app.services.agentic_precheck_execution import (
    AgenticPrecheckExecutionKernel,
    AgenticPrecheckStepResult,
)
from app.services.agentic_precheck_guard import CandidateGuardDecision


AgenticPrecheckDecisionProvider = Callable[
    [AgenticPrecheckDecisionContext],
    CandidateSelection | Awaitable[CandidateSelection],
]

_EXTERNAL_ACTIONS = {
    "lookup_policy",
    "check_materials",
    "calculate_reimbursement",
    "create_draft",
    "get_operation_status",
}


def _usage_model(
    *,
    decisions: int,
    tool_executions: int,
    rejected_selections: int,
    user_interactions: int,
    draft_creations: int,
    status_lookups: int,
    policy_lookups: dict[str, int],
) -> AgenticPrecheckLoopUsage:
    return AgenticPrecheckLoopUsage(
        decision_rounds=decisions,
        tool_executions=tool_executions,
        rejected_selections=rejected_selections,
        user_interactions=user_interactions,
        draft_creations=draft_creations,
        status_lookups=status_lookups,
        policy_lookups=tuple(
            WorkItemPolicyLookupUsage(work_item_id=item_id, count=count)
            for item_id, count in sorted(policy_lookups.items())
        ),
    )


def build_agentic_precheck_decision_context(
    state: AgenticPrecheckState,
    *,
    candidate_snapshot: CandidateActionSet,
    decision_round: int,
    usage: AgenticPrecheckLoopUsage,
    budget: AgenticPrecheckLoopBudget,
) -> AgenticPrecheckDecisionContext:
    lookup_counts = {
        item.work_item_id: item.count for item in usage.policy_lookups
    }
    return AgenticPrecheckDecisionContext(
        task_id=state.task_id,
        task_status=state.status,
        state_version=state.state_version,
        decision_round=decision_round,
        preferences=state.preferences,
        work_items=tuple(
            AgenticWorkItemDecisionSummary(
                work_item_id=item.work_item_id,
                expense_category=item.expense_category,
                policy_status=item.policy_status,
                material_status=item.material_status,
                calculation_status=item.calculation_status,
                adjustment_status=item.adjustment_status,
                disposition=item.disposition,
                pending_fact_count=len(item.pending_fact_fields),
                risk_flags=item.risk_flags,
                remaining_policy_lookups=max(
                    0,
                    budget.max_policy_lookups_per_item
                    - lookup_counts.get(item.work_item_id, 0),
                ),
            )
            for item in sorted(
                state.work_items,
                key=lambda current: current.work_item_id,
            )
        ),
        candidate_snapshot=candidate_snapshot,
        remaining_decisions=max(
            0, budget.max_decisions - usage.decision_rounds
        ),
        remaining_tool_executions=max(
            0,
            budget.max_tool_executions - usage.tool_executions,
        ),
        remaining_rejected_selections=max(
            0,
            budget.max_rejected_selections - usage.rejected_selections,
        ),
        remaining_user_interactions=max(
            0,
            budget.max_user_interactions - usage.user_interactions,
        ),
        remaining_draft_creations=max(
            0,
            budget.max_draft_creations - usage.draft_creations,
        ),
        remaining_status_lookups=max(
            0,
            budget.max_status_lookups - usage.status_lookups,
        ),
    )


def _budget_block_reason(
    candidate: PrecheckCandidateAction,
    *,
    usage: AgenticPrecheckLoopUsage,
    budget: AgenticPrecheckLoopBudget,
) -> AgenticLoopStopReason | None:
    if (
        candidate.action_type in _EXTERNAL_ACTIONS
        and usage.tool_executions >= budget.max_tool_executions
    ):
        return "tool_execution_limit"
    if candidate.action_type == "lookup_policy":
        target = candidate.target_work_item_ids[0]
        count = next(
            (
                item.count
                for item in usage.policy_lookups
                if item.work_item_id == target
            ),
            0,
        )
        if count >= budget.max_policy_lookups_per_item:
            return "policy_lookup_limit"
    if candidate.action_type in {
        "request_user_input",
        "calculate_reimbursement",
    } and usage.user_interactions >= budget.max_user_interactions:
        return "user_interaction_limit"
    if (
        candidate.action_type == "create_draft"
        and usage.draft_creations >= budget.max_draft_creations
    ):
        return "draft_creation_limit"
    if (
        candidate.action_type == "get_operation_status"
        and usage.status_lookups >= budget.max_status_lookups
    ):
        return "status_lookup_limit"
    return None


def _budgeted_snapshot(
    snapshot: CandidateActionSet,
    *,
    usage: AgenticPrecheckLoopUsage,
    budget: AgenticPrecheckLoopBudget,
) -> tuple[CandidateActionSet, AgenticLoopStopReason | None]:
    allowed = tuple(
        candidate
        for candidate in snapshot.candidates
        if _budget_block_reason(
            candidate,
            usage=usage,
            budget=budget,
        )
        is None
    )
    if allowed:
        return snapshot.model_copy(update={"candidates": allowed}), None
    if not snapshot.candidates:
        return snapshot, "no_legal_actions"
    first_reason = _budget_block_reason(
        snapshot.candidates[0],
        usage=usage,
        budget=budget,
    )
    return snapshot.model_copy(update={"candidates": ()}), first_reason


def _trace_candidates(
    snapshot: CandidateActionSet,
) -> tuple[AgenticTraceCandidate, ...]:
    return tuple(
        AgenticTraceCandidate(
            candidate_id=candidate.candidate_id,
            action_type=candidate.action_type,
            target_work_item_ids=candidate.target_work_item_ids,
        )
        for candidate in snapshot.candidates
    )


def _result(
    *,
    state: AgenticPrecheckState,
    stop_reason: AgenticLoopStopReason,
    usage: AgenticPrecheckLoopUsage,
    trace: list[AgenticPrecheckTraceEvent],
) -> ControlledAgenticPrecheckRunResult:
    return ControlledAgenticPrecheckRunResult(
        state=state,
        loop_stop_reason=stop_reason,
        usage=usage,
        trace_events=tuple(trace),
    )


async def run_controlled_agentic_precheck_loop(
    state: AgenticPrecheckState,
    *,
    decide: AgenticPrecheckDecisionProvider,
    kernel: AgenticPrecheckExecutionKernel,
    budget: AgenticPrecheckLoopBudget = AgenticPrecheckLoopBudget(),
) -> ControlledAgenticPrecheckRunResult:
    """Run bounded Agent choices while the program owns all effects."""

    current = state
    decisions = 0
    tool_executions = 0
    rejected_selections = 0
    user_interactions = 0
    draft_creations = 0
    status_lookups = 0
    policy_lookups: dict[str, int] = {}
    trace: list[AgenticPrecheckTraceEvent] = []

    while True:
        usage = _usage_model(
            decisions=decisions,
            tool_executions=tool_executions,
            rejected_selections=rejected_selections,
            user_interactions=user_interactions,
            draft_creations=draft_creations,
            status_lookups=status_lookups,
            policy_lookups=policy_lookups,
        )
        if current.status == "awaiting_user_input":
            return _result(
                state=current,
                stop_reason="awaiting_user_input",
                usage=usage,
                trace=trace,
            )
        if current.status in {"completed", "stopped"}:
            return _result(
                state=current,
                stop_reason="business_terminal",
                usage=usage,
                trace=trace,
            )
        if decisions >= budget.max_decisions:
            return _result(
                state=current,
                stop_reason="decision_limit",
                usage=usage,
                trace=trace,
            )
        if rejected_selections >= budget.max_rejected_selections:
            return _result(
                state=current,
                stop_reason="rejection_limit",
                usage=usage,
                trace=trace,
            )

        raw_snapshot = enumerate_agentic_precheck_candidates(current)
        snapshot, budget_stop = _budgeted_snapshot(
            raw_snapshot,
            usage=usage,
            budget=budget,
        )
        if not snapshot.candidates:
            return _result(
                state=current,
                stop_reason=budget_stop or "no_legal_actions",
                usage=usage,
                trace=trace,
            )

        context = build_agentic_precheck_decision_context(
            current,
            candidate_snapshot=snapshot,
            decision_round=decisions + 1,
            usage=usage,
            budget=budget,
        )
        selection = decide(context)
        if isawaitable(selection):
            selection = await selection
        if not isinstance(selection, CandidateSelection):
            raise TypeError("Agent决策器必须返回CandidateSelection")

        before = current
        if selection.candidate_id not in {
            candidate.candidate_id for candidate in snapshot.candidates
        }:
            step = AgenticPrecheckStepResult(
                selection=selection,
                guard=CandidateGuardDecision(
                    allowed=False,
                    error="unknown_candidate",
                    reason_code="candidate_not_in_budgeted_snapshot",
                ),
                previous_state_version=current.state_version,
                state=current,
                action_applied=False,
                tool_executed=False,
            )
        else:
            step = kernel.execute_one(current, selection)
        decisions += 1
        if step.tool_executed:
            tool_executions += 1
        if not step.guard.allowed:
            rejected_selections += 1
        current = step.state

        selected_candidate = next(
            (
                candidate
                for candidate in snapshot.candidates
                if candidate.candidate_id == selection.candidate_id
            ),
            None,
        )
        if step.guard.allowed and selected_candidate is not None:
            if selected_candidate.action_type == "lookup_policy":
                target = selected_candidate.target_work_item_ids[0]
                policy_lookups[target] = policy_lookups.get(target, 0) + 1
            if selected_candidate.action_type == "create_draft":
                draft_creations += 1
            if selected_candidate.action_type == "get_operation_status":
                status_lookups += 1
        if (
            before.status != "awaiting_user_input"
            and current.status == "awaiting_user_input"
        ):
            user_interactions += 1

        guard_outcome = (
            "allowed" if step.guard.allowed else step.guard.error
        )
        if guard_outcome is None:
            raise RuntimeError("Guard拒绝结果缺少错误代码")
        trace.append(
            AgenticPrecheckTraceEvent(
                sequence=len(trace) + 1,
                state_version_before=before.state_version,
                candidates=_trace_candidates(snapshot),
                selected_candidate_id=selection.candidate_id,
                selected_reason_code=selection.reason_code,
                guard_outcome=guard_outcome,
                action_applied=step.action_applied,
                tool_executed=step.tool_executed,
                state_version_after=current.state_version,
            )
        )
