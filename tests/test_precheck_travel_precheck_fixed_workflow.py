from app.models.travel_precheck_workflow import FixedWorkflowBudget
from app.services.precheck_draft_store import InMemoryPrecheckDraftStore
from app.services.travel_precheck_execution import (
    TravelPrecheckExecutionKernel,
)
from app.services.travel_precheck_fixed_workflow import (
    run_fixed_precheck_workflow,
)
from app.services.travel_precheck_transitions import (
    record_adjustment_confirmation,
    start_travel_precheck,
)
from tests.test_precheck_travel_precheck_execution import (
    CommitThenTimeoutPort,
    _case_data,
    _new_state,
)


def _kernel(*, case_data=None, draft_port=None):
    return TravelPrecheckExecutionKernel(
        case_data=case_data or _case_data(),
        draft_port=draft_port or InMemoryPrecheckDraftStore(),
    )


def test_fixed_workflow_completes_same_happy_path_without_decisions() -> None:
    drafts = InMemoryPrecheckDraftStore()

    result = run_fixed_precheck_workflow(
        _new_state("workflow-happy"),
        kernel=_kernel(draft_port=drafts),
    )

    assert result.state.business_outcome == "draft_created"
    assert result.workflow_stop_reason == "business_terminal"
    assert result.decision_requests == 0
    assert result.tool_executions == 4
    assert drafts.draft_count == 1
    assert [event.tool_name for event in result.trace_events] == [
        "policy_lookup",
        "check_materials",
        "calculate_reimbursement",
        "create_draft",
    ]


def test_fixed_workflow_stops_before_tools_when_user_facts_missing() -> None:
    waiting = start_travel_precheck(
        task_id="workflow-waiting",
        goal="draft_precheck",
        missing_fields=("funding_type",),
    )

    result = run_fixed_precheck_workflow(waiting, kernel=_kernel())

    assert result.workflow_stop_reason == "awaiting_user_input"
    assert result.tool_executions == 0
    assert result.decision_requests == 0


def test_fixed_workflow_recovers_commit_timeout_with_status_lookup() -> None:
    port = CommitThenTimeoutPort()

    result = run_fixed_precheck_workflow(
        _new_state("workflow-timeout"),
        kernel=_kernel(draft_port=port),
    )

    assert result.state.business_outcome == "draft_created"
    assert result.tool_executions == 5
    assert result.trace_events[-1].tool_name == "get_operation_status"
    assert port.store.draft_count == 1


def test_fixed_workflow_stops_at_tool_budget_without_extra_step() -> None:
    result = run_fixed_precheck_workflow(
        _new_state("workflow-step-limit"),
        kernel=_kernel(),
        budget=FixedWorkflowBudget(max_tool_executions=2),
    )

    assert result.workflow_stop_reason == "tool_step_limit"
    assert result.state.phase == "calculation"
    assert result.tool_executions == 2


def test_adjustment_waits_for_user_then_resumes_without_repeating_tools() -> None:
    kernel = _kernel(case_data=_case_data(claimed_amount_fen=80_000))
    waiting = run_fixed_precheck_workflow(
        _new_state("workflow-adjustment"),
        kernel=kernel,
    )

    assert waiting.workflow_stop_reason == "awaiting_user_input"
    assert waiting.state.phase == "awaiting_confirmation"
    assert waiting.tool_executions == 3

    confirmed = record_adjustment_confirmation(
        waiting.state,
        confirmed=True,
    )
    completed = run_fixed_precheck_workflow(
        confirmed,
        kernel=kernel,
    )

    assert completed.state.business_outcome == "draft_created"
    assert completed.tool_executions == 1
    assert completed.trace_events[0].tool_name == "create_draft"


def test_incomplete_materials_end_without_calculation_or_draft() -> None:
    case_data = _case_data().model_copy(update={"provided_materials": ()})
    drafts = InMemoryPrecheckDraftStore()

    result = run_fixed_precheck_workflow(
        _new_state("workflow-missing-material"),
        kernel=_kernel(case_data=case_data, draft_port=drafts),
    )

    assert result.state.business_outcome == "materials_incomplete"
    assert result.tool_executions == 2
    assert drafts.draft_count == 0
