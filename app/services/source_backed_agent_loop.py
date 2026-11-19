"""Bounded controlled-Agent loop for the source-backed V2 precheck."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from inspect import isawaitable

from app.models.source_backed_agent_action import (
    SourceBackedCandidateAction,
    SourceBackedCandidateSelection,
    SourceBackedCandidateSet,
)
from app.models.source_backed_agent_loop import (
    SourceBackedAgentDecisionContext,
    SourceBackedAgentLoopBudget,
    SourceBackedAgentLoopUsage,
    SourceBackedAgentRunResult,
    SourceBackedAgentTraceEvent,
    SourceBackedLoopStopReason,
    SourceBackedPolicyLookupUsage,
    SourceBackedTraceCandidate,
    SourceBackedWorkItemDecisionSummary,
)
from app.models.source_backed_agent_state import SourceBackedAgentState
from app.models.source_backed_rule_catalog import SourceBackedRuleCatalog
from app.services.source_backed_agent_candidates import (
    enumerate_source_backed_agent_candidates,
)
from app.services.source_backed_agent_execution import (
    SourceBackedAgentExecutionKernel,
    SourceBackedAgentStepResult,
)
from app.services.source_backed_agent_guard import SourceBackedGuardDecision


SourceBackedDecisionProvider = Callable[
    [SourceBackedAgentDecisionContext],
    SourceBackedCandidateSelection
    | Awaitable[SourceBackedCandidateSelection],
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
    human_review_routes: int,
    draft_creations: int,
    status_lookups: int,
    policy_lookups: dict[str, int],
) -> SourceBackedAgentLoopUsage:
    return SourceBackedAgentLoopUsage(
        decision_rounds=decisions,
        tool_executions=tool_executions,
        rejected_selections=rejected_selections,
        user_interactions=user_interactions,
        human_review_routes=human_review_routes,
        draft_creations=draft_creations,
        status_lookups=status_lookups,
        policy_lookups=tuple(
            SourceBackedPolicyLookupUsage(work_item_id=item_id, count=count)
            for item_id, count in sorted(policy_lookups.items())
        ),
    )


def build_source_backed_agent_decision_context(
    state: SourceBackedAgentState,
    *,
    candidate_snapshot: SourceBackedCandidateSet,
    decision_round: int,
    usage: SourceBackedAgentLoopUsage,
    budget: SourceBackedAgentLoopBudget,
) -> SourceBackedAgentDecisionContext:
    lookup_counts = {
        item.work_item_id: item.count for item in usage.policy_lookups
    }
    return SourceBackedAgentDecisionContext(
        task_id=state.task_id,
        task_status=state.status,
        state_version=state.state_version,
        decision_round=decision_round,
        work_items=tuple(
            SourceBackedWorkItemDecisionSummary(
                work_item_id=item.work_item_id,
                category=item.category,
                material_policy_status=(
                    item.material_policy_result.status
                    if item.material_policy_result is not None
                    else None
                ),
                material_decision_status=(
                    item.material_result.decision_status
                    if item.material_result is not None
                    else None
                ),
                calculation_policy_status=(
                    item.calculation_policy_result.status
                    if item.calculation_policy_result is not None
                    else None
                ),
                calculation_status=(
                    item.calculation_result.status
                    if item.calculation_result is not None
                    else None
                ),
                adjustment_status=item.adjustment_status,
                disposition=item.disposition,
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
            0,
            budget.max_decisions - usage.decision_rounds,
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


def _state_stop_reason(
    state: SourceBackedAgentState,
) -> SourceBackedLoopStopReason | None:
    return {
        "awaiting_user_input": "awaiting_user_input",
        "human_review": "human_review_required",
        "completed": "completed",
        "stopped": "stopped",
    }.get(state.status)  # type: ignore[return-value]


def _budget_block_reason(
    candidate: SourceBackedCandidateAction,
    *,
    usage: SourceBackedAgentLoopUsage,
    budget: SourceBackedAgentLoopBudget,
) -> SourceBackedLoopStopReason | None:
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
    if (
        candidate.action_type == "request_user_input"
        and usage.user_interactions >= budget.max_user_interactions
    ):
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
    snapshot: SourceBackedCandidateSet,
    *,
    usage: SourceBackedAgentLoopUsage,
    budget: SourceBackedAgentLoopBudget,
) -> tuple[SourceBackedCandidateSet, SourceBackedLoopStopReason | None]:
    candidates = tuple(
        candidate
        for candidate in snapshot.candidates
        if _budget_block_reason(
            candidate,
            usage=usage,
            budget=budget,
        )
        is None
    )
    if candidates:
        return snapshot.model_copy(update={"candidates": candidates}), None
    if not snapshot.candidates:
        return snapshot, "no_legal_actions"
    return (
        snapshot.model_copy(update={"candidates": ()}),
        _budget_block_reason(
            snapshot.candidates[0],
            usage=usage,
            budget=budget,
        ),
    )


def _trace_candidates(
    snapshot: SourceBackedCandidateSet,
) -> tuple[SourceBackedTraceCandidate, ...]:
    return tuple(
        SourceBackedTraceCandidate(
            candidate_id=candidate.candidate_id,
            action_type=candidate.action_type,
            target_work_item_ids=candidate.target_work_item_ids,
            policy_purpose=candidate.policy_purpose,
            user_input_kind=candidate.user_input_kind,
        )
        for candidate in snapshot.candidates
    )


def _result(
    *,
    state: SourceBackedAgentState,
    stop_reason: SourceBackedLoopStopReason,
    usage: SourceBackedAgentLoopUsage,
    trace: list[SourceBackedAgentTraceEvent],
) -> SourceBackedAgentRunResult:
    return SourceBackedAgentRunResult(
        state=state,
        loop_stop_reason=stop_reason,
        usage=usage,
        trace_events=tuple(trace),
    )


async def run_source_backed_agent_loop(
    state: SourceBackedAgentState,
    *,
    decide: SourceBackedDecisionProvider,
    kernel: SourceBackedAgentExecutionKernel,
    catalog: SourceBackedRuleCatalog,
    budget: SourceBackedAgentLoopBudget = SourceBackedAgentLoopBudget(),
) -> SourceBackedAgentRunResult:
    """Run bounded V2 decisions while the program owns every side effect."""

    current = state
    decisions = 0
    tool_executions = 0
    rejected_selections = 0
    user_interactions = 0
    human_review_routes = 0
    draft_creations = 0
    status_lookups = 0
    policy_lookups: dict[str, int] = {}
    trace: list[SourceBackedAgentTraceEvent] = []

    while True:
        usage = _usage_model(
            decisions=decisions,
            tool_executions=tool_executions,
            rejected_selections=rejected_selections,
            user_interactions=user_interactions,
            human_review_routes=human_review_routes,
            draft_creations=draft_creations,
            status_lookups=status_lookups,
            policy_lookups=policy_lookups,
        )
        state_stop = _state_stop_reason(current)
        if state_stop is not None:
            return _result(
                state=current,
                stop_reason=state_stop,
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

        raw_snapshot = enumerate_source_backed_agent_candidates(
            current,
            catalog=catalog,
        )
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

        context = build_source_backed_agent_decision_context(
            current,
            candidate_snapshot=snapshot,
            decision_round=decisions + 1,
            usage=usage,
            budget=budget,
        )
        selection = decide(context)
        if isawaitable(selection):
            selection = await selection
        if not isinstance(selection, SourceBackedCandidateSelection):
            raise TypeError("V2 Agent决策器必须返回SourceBackedCandidateSelection")

        before = current
        selected_candidate = next(
            (
                candidate
                for candidate in snapshot.candidates
                if candidate.candidate_id == selection.candidate_id
            ),
            None,
        )
        if selected_candidate is None:
            step = SourceBackedAgentStepResult(
                selection=selection,
                guard=SourceBackedGuardDecision(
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
            step = await kernel.execute_one(current, selection)

        decisions += 1
        if step.tool_executed:
            tool_executions += 1
        if not step.guard.allowed:
            rejected_selections += 1
        current = step.state

        if step.guard.allowed and selected_candidate is not None:
            action_type = selected_candidate.action_type
            if action_type == "lookup_policy":
                target = selected_candidate.target_work_item_ids[0]
                policy_lookups[target] = policy_lookups.get(target, 0) + 1
            elif action_type == "request_user_input":
                user_interactions += 1
            elif action_type == "request_human_review":
                human_review_routes += 1
            elif action_type == "create_draft":
                draft_creations += 1
            elif action_type == "get_operation_status":
                status_lookups += 1

        guard_outcome = (
            "allowed" if step.guard.allowed else step.guard.error
        )
        if guard_outcome is None:
            raise RuntimeError("Guard拒绝结果缺少错误代码")
        trace.append(
            SourceBackedAgentTraceEvent(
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
