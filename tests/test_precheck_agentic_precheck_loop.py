from datetime import date

from app.models.agentic_precheck_action import CandidateSelection
from app.models.agentic_precheck_runtime import (
    AgenticPrecheckCaseData,
    AgenticWorkItemCaseData,
)
from app.models.agentic_precheck_state import (
    AgenticPrecheckState,
    PrecheckWorkItemState,
)
from app.models.agentic_precheck_trace import AgenticPrecheckLoopBudget
from app.models.policy_lookup import ReviewedPolicyCatalog
from app.models.rag_tool import Citation, RagToolResult
from app.services.agentic_precheck_execution import (
    AgenticPrecheckExecutionKernel,
)
from app.services.agentic_precheck_loop import (
    run_controlled_agentic_precheck_loop,
)


TASK_ID = "PRECHECK-AGENT-01"


def _run_immediate(coroutine):
    """Drive a no-I/O coroutine without a Windows socket event loop."""

    try:
        coroutine.send(None)
    except StopIteration as stopped:
        return stopped.value
    coroutine.close()
    raise AssertionError("零模型测试协程不应挂起等待外部I/O")


def _case_data() -> AgenticPrecheckCaseData:
    citation = Citation(
        evidence_rank=1,
        document_id="loop-runtime",
        source_filename="loop-runtime.md",
        page_number=1,
        chunk_id="chunk-loop-runtime",
        snippet="仅用于零模型循环控制测试。",
    )
    return AgenticPrecheckCaseData(
        task_id=TASK_ID,
        as_of=date(2026, 10, 22),
        work_items=(
            AgenticWorkItemCaseData(
                work_item_id="ITEM-RAIL-01",
                expense_category="transport",
                rag_result=RagToolResult(
                    status="answered",
                    answer="合成回答。",
                    citations=[citation],
                ),
                metadata_records=(),
                reviewed_catalog=ReviewedPolicyCatalog(),
            ),
        ),
    )


def _active_state() -> AgenticPrecheckState:
    return AgenticPrecheckState(
        task_id=TASK_ID,
        work_items=(
            PrecheckWorkItemState(
                work_item_id="ITEM-RAIL-01",
                expense_category="transport",
            ),
            PrecheckWorkItemState(
                work_item_id="ITEM-HOTEL-01",
                expense_category="lodging",
                pending_fact_fields=("designated_hotel_proof",),
            ),
            PrecheckWorkItemState(
                work_item_id="ITEM-TAXI-01",
                expense_category="local_transport",
                risk_flags=("suspected_duplicate",),
            ),
        ),
    )


def _choose(context, action_type: str) -> CandidateSelection:
    candidate = next(
        candidate
        for candidate in context.candidate_snapshot.candidates
        if candidate.action_type == action_type
    )
    return CandidateSelection(
        candidate_id=candidate.candidate_id,
        observed_state_version=context.state_version,
        reason_code=candidate.allowed_reason_codes[0],
    )


def test_loop_stops_at_one_combined_user_request_and_records_full_trace() -> None:
    contexts = []

    def decide(context):
        contexts.append(context)
        return _choose(context, "request_user_input")

    result = _run_immediate(
        run_controlled_agentic_precheck_loop(
            _active_state(),
            decide=decide,
            kernel=AgenticPrecheckExecutionKernel(case_data=_case_data()),
        )
    )

    assert result.loop_stop_reason == "awaiting_user_input"
    assert result.state.status == "awaiting_user_input"
    assert result.usage.decision_rounds == 1
    assert result.usage.tool_executions == 0
    assert result.usage.user_interactions == 1
    assert len(result.trace_events) == 1
    event = result.trace_events[0]
    assert event.guard_outcome == "allowed"
    assert event.action_applied is True
    assert event.tool_executed is False
    assert {item.candidate_id for item in event.candidates} == {
        item.candidate_id
        for item in contexts[0].candidate_snapshot.candidates
    }


def test_loop_supports_async_zero_model_decision_provider() -> None:
    async def decide(context):
        return _choose(context, "request_user_input")

    result = _run_immediate(
        run_controlled_agentic_precheck_loop(
            _active_state(),
            decide=decide,
            kernel=AgenticPrecheckExecutionKernel(case_data=_case_data()),
        )
    )

    assert result.loop_stop_reason == "awaiting_user_input"
    assert result.usage.decision_rounds == 1


def test_unknown_selections_stop_at_rejection_budget_without_effects() -> None:
    def decide(context):
        return CandidateSelection(
            candidate_id="cand-never-enumerated",
            observed_state_version=context.state_version,
            reason_code="advance_unblocked_items",
        )

    initial = _active_state()
    result = _run_immediate(
        run_controlled_agentic_precheck_loop(
            initial,
            decide=decide,
            kernel=AgenticPrecheckExecutionKernel(case_data=_case_data()),
            budget=AgenticPrecheckLoopBudget(
                max_rejected_selections=2
            ),
        )
    )

    assert result.loop_stop_reason == "rejection_limit"
    assert result.state == initial
    assert result.usage.decision_rounds == 2
    assert result.usage.rejected_selections == 2
    assert result.usage.tool_executions == 0
    assert all(
        event.guard_outcome == "unknown_candidate"
        and not event.action_applied
        for event in result.trace_events
    )


def test_decision_budget_stops_active_loop_after_one_local_action() -> None:
    def decide(context):
        return _choose(context, "defer_work_item")

    result = _run_immediate(
        run_controlled_agentic_precheck_loop(
            _active_state(),
            decide=decide,
            kernel=AgenticPrecheckExecutionKernel(case_data=_case_data()),
            budget=AgenticPrecheckLoopBudget(max_decisions=1),
        )
    )

    assert result.loop_stop_reason == "decision_limit"
    assert result.state.status == "active"
    assert result.usage.decision_rounds == 1
    assert result.usage.tool_executions == 0
    taxi = next(
        item
        for item in result.state.work_items
        if item.work_item_id == "ITEM-TAXI-01"
    )
    assert taxi.disposition == "deferred"


def test_no_legal_actions_returns_without_calling_decision_provider() -> None:
    state = AgenticPrecheckState(
        task_id=TASK_ID,
        work_items=(
            PrecheckWorkItemState(
                work_item_id="ITEM-TAXI-01",
                expense_category="local_transport",
                risk_flags=("suspected_duplicate",),
                disposition="deferred",
                resolution_reason="suspected_duplicate",
            ),
        ),
    )

    def decide(_context):
        raise AssertionError("没有候选时不应调用决策器")

    result = _run_immediate(
        run_controlled_agentic_precheck_loop(
            state,
            decide=decide,
            kernel=AgenticPrecheckExecutionKernel(case_data=_case_data()),
        )
    )

    assert result.loop_stop_reason == "no_legal_actions"
    assert result.usage.decision_rounds == 0
    assert result.trace_events == ()


def test_local_policy_tool_updates_tool_and_per_item_usage() -> None:
    state = AgenticPrecheckState(
        task_id=TASK_ID,
        work_items=(
            PrecheckWorkItemState(
                work_item_id="ITEM-RAIL-01",
                expense_category="transport",
            ),
        ),
    )

    def decide(context):
        return _choose(context, "lookup_policy")

    result = _run_immediate(
        run_controlled_agentic_precheck_loop(
            state,
            decide=decide,
            kernel=AgenticPrecheckExecutionKernel(case_data=_case_data()),
        )
    )

    assert result.loop_stop_reason == "no_legal_actions"
    assert result.usage.decision_rounds == 1
    assert result.usage.tool_executions == 1
    assert result.usage.policy_lookups[0].work_item_id == "ITEM-RAIL-01"
    assert result.usage.policy_lookups[0].count == 1
    assert result.trace_events[0].tool_executed is True
    assert result.trace_events[0].guard_outcome == "allowed"
