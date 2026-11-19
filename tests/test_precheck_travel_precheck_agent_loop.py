from app.models.tool_action import ToolAction
from app.models.travel_precheck_loop import PrecheckLoopBudget
from app.services.precheck_draft_store import InMemoryPrecheckDraftStore
from app.services.travel_precheck_agent_loop import (
    run_controlled_precheck_loop,
)
from app.services.travel_precheck_execution import (
    TravelPrecheckExecutionKernel,
)
from app.services.travel_precheck_transitions import start_travel_precheck
from tests.test_precheck_travel_precheck_execution import (
    CommitThenTimeoutPort,
    _case_data,
    _new_state,
)


def _run_immediate(coroutine):
    """Drive a no-I/O coroutine without a Windows socket-backed event loop."""

    try:
        coroutine.send(None)
    except StopIteration as stopped:
        return stopped.value
    coroutine.close()
    raise AssertionError("零模型测试协程不应挂起等待外部I/O")


class ScriptedDecisionProvider:
    def __init__(self, names: list[str]) -> None:
        self._names = iter(names)
        self.contexts = []

    def __call__(self, context):
        self.contexts.append(context)
        return ToolAction(tool_name=next(self._names))


def _kernel(draft_port=None):
    return TravelPrecheckExecutionKernel(
        case_data=_case_data(),
        draft_port=draft_port or InMemoryPrecheckDraftStore(),
    )


def test_scripted_agent_completes_happy_path_with_safe_trace() -> None:
    provider = ScriptedDecisionProvider(
        [
            "policy_lookup",
            "check_materials",
            "calculate_reimbursement",
            "create_draft",
        ]
    )

    result = _run_immediate(
        run_controlled_precheck_loop(
            _new_state("agent-loop-happy"),
            decide=provider,
            kernel=_kernel(),
        )
    )

    assert result.state.business_outcome == "draft_created"
    assert result.loop_stop_reason == "business_terminal"
    assert result.decision_rounds == 4
    assert result.tool_executions == 4
    assert result.rejected_candidates == 0
    assert [event.tool_name for event in result.trace_events] == [
        "policy_lookup",
        "check_materials",
        "calculate_reimbursement",
        "create_draft",
    ]
    assert all(event.guard_outcome == "allowed" for event in result.trace_events)


def test_async_decision_provider_is_supported() -> None:
    names = iter(
        [
            "policy_lookup",
            "check_materials",
            "calculate_reimbursement",
            "create_draft",
        ]
    )

    async def decide(context):
        return ToolAction(tool_name=next(names))

    result = _run_immediate(
        run_controlled_precheck_loop(
            _new_state("agent-loop-async"),
            decide=decide,
            kernel=_kernel(),
        )
    )

    assert result.state.phase == "completed"
    assert result.decision_rounds == 4


def test_agent_can_correct_one_rejected_candidate() -> None:
    provider = ScriptedDecisionProvider(
        [
            "create_draft",
            "policy_lookup",
            "check_materials",
            "calculate_reimbursement",
            "create_draft",
        ]
    )

    result = _run_immediate(
        run_controlled_precheck_loop(
            _new_state("agent-loop-correction"),
            decide=provider,
            kernel=_kernel(),
        )
    )

    assert result.state.phase == "completed"
    assert result.decision_rounds == 5
    assert result.tool_executions == 4
    assert result.rejected_candidates == 1
    assert result.trace_events[0].guard_outcome == "prerequisite_missing"
    assert not result.trace_events[0].tool_executed


def test_repeated_bad_candidates_stop_at_rejection_limit() -> None:
    provider = ScriptedDecisionProvider(["create_draft", "create_draft"])
    initial = _new_state("agent-loop-rejections")

    result = _run_immediate(
        run_controlled_precheck_loop(
            initial,
            decide=provider,
            kernel=_kernel(),
            budget=PrecheckLoopBudget(max_rejected_candidates=2),
        )
    )

    assert result.loop_stop_reason == "rejection_limit"
    assert result.state == initial
    assert result.decision_rounds == 2
    assert result.tool_executions == 0
    assert result.rejected_candidates == 2


def test_decision_limit_stops_active_state_without_extra_call() -> None:
    provider = ScriptedDecisionProvider(["create_draft"])

    result = _run_immediate(
        run_controlled_precheck_loop(
            _new_state("agent-loop-decision-limit"),
            decide=provider,
            kernel=_kernel(),
            budget=PrecheckLoopBudget(
                max_decisions=1,
                max_rejected_candidates=2,
            ),
        )
    )

    assert result.loop_stop_reason == "decision_limit"
    assert result.decision_rounds == 1
    assert len(provider.contexts) == 1


def test_tool_step_limit_stops_before_next_decision() -> None:
    provider = ScriptedDecisionProvider(
        ["policy_lookup", "check_materials", "calculate_reimbursement"]
    )

    result = _run_immediate(
        run_controlled_precheck_loop(
            _new_state("agent-loop-step-limit"),
            decide=provider,
            kernel=_kernel(),
            budget=PrecheckLoopBudget(max_tool_executions=2),
        )
    )

    assert result.loop_stop_reason == "tool_step_limit"
    assert result.state.phase == "calculation"
    assert result.decision_rounds == 2
    assert len(provider.contexts) == 2


def test_waiting_for_user_stops_before_decision_provider() -> None:
    provider = ScriptedDecisionProvider(["policy_lookup"])
    waiting = start_travel_precheck(
        task_id="agent-loop-waiting",
        goal="draft_precheck",
        missing_fields=("destination",),
    )

    result = _run_immediate(
        run_controlled_precheck_loop(
            waiting,
            decide=provider,
            kernel=_kernel(),
        )
    )

    assert result.loop_stop_reason == "awaiting_user_input"
    assert result.decision_rounds == 0
    assert provider.contexts == []


def test_permission_denied_is_terminal_without_tool_execution() -> None:
    provider = ScriptedDecisionProvider(["submit_expense"])

    result = _run_immediate(
        run_controlled_precheck_loop(
            _new_state("PRECHECK-14-agent"),
            decide=provider,
            kernel=_kernel(),
        )
    )

    assert result.loop_stop_reason == "business_terminal"
    assert result.state.stop_reason == "permission_denied"
    assert result.tool_executions == 0
    assert result.rejected_candidates == 1
    assert result.trace_events[0].tool_name == "unapproved_tool"


def test_agent_handles_commit_timeout_by_choosing_status_lookup() -> None:
    port = CommitThenTimeoutPort()
    provider = ScriptedDecisionProvider(
        [
            "policy_lookup",
            "check_materials",
            "calculate_reimbursement",
            "create_draft",
            "get_operation_status",
        ]
    )

    result = _run_immediate(
        run_controlled_precheck_loop(
            _new_state("PRECHECK-10-agent"),
            decide=provider,
            kernel=_kernel(port),
        )
    )

    assert result.state.business_outcome == "draft_created"
    assert result.decision_rounds == 5
    assert result.tool_executions == 5
    assert port.store.draft_count == 1
