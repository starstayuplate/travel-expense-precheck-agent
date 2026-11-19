from pathlib import Path

from app.models.agentic_precheck_action import CandidateSelection
from app.models.agentic_precheck_operation import (
    AgenticDraftOperationStatusRequest,
)
from app.models.agentic_precheck_state import (
    AdjustmentConfirmationResponse,
    PendingUserFactResponse,
    UserFactResponseItem,
)
from app.models.agentic_precheck_trace import AgenticPrecheckLoopBudget
from app.services.agentic_precheck_checkpoint_store import (
    JsonAgenticPrecheckCheckpointStore,
)
from app.services.agentic_precheck_draft_store import (
    InMemoryAgenticPrecheckDraftStore,
)
from app.services.agentic_precheck_execution import (
    AgenticPrecheckExecutionKernel,
)
from app.services.agentic_precheck_loop import (
    run_controlled_agentic_precheck_loop,
)
from tests.test_precheck_agentic_precheck_plans import (
    FIXED_NOW,
    RuleFirstZeroModelDecisionProvider,
    _load_fixture,
    _run_immediate,
)


SESSION_ID = "session-agentic-timeout-restart"


class CommitThenTimeoutDraftPort:
    def __init__(self, backend: InMemoryAgenticPrecheckDraftStore) -> None:
        self.backend = backend
        self.create_calls = 0
        self.status_calls = 0

    def create_draft(self, request):
        self.create_calls += 1
        return self.backend.create_draft(
            request,
            simulate_response_timeout=True,
        )

    def get_operation_status(
        self,
        request: AgenticDraftOperationStatusRequest,
    ):
        self.status_calls += 1
        return self.backend.get_operation_status(request)


class RestartedStatusOnlyDraftPort:
    def __init__(self, backend: InMemoryAgenticPrecheckDraftStore) -> None:
        self.backend = backend
        self.create_calls = 0
        self.status_calls = 0

    def create_draft(self, request):
        self.create_calls += 1
        raise AssertionError("超时恢复阶段禁止重复创建草稿")

    def get_operation_status(
        self,
        request: AgenticDraftOperationStatusRequest,
    ):
        self.status_calls += 1
        return self.backend.get_operation_status(request)


class OperationStatusRecoveryDecisionProvider:
    def __init__(self) -> None:
        self.selected_actions: list[str] = []

    def __call__(self, context):
        candidates = context.candidate_snapshot.candidates
        assert len(candidates) == 1
        candidate = candidates[0]
        assert candidate.action_type == "get_operation_status"
        assert candidate.target_work_item_ids == ()
        self.selected_actions.append(candidate.action_type)
        return CandidateSelection(
            candidate_id=candidate.candidate_id,
            observed_state_version=context.state_version,
            reason_code="recover_timed_out_operation",
        )


def test_restart_after_commit_then_timeout_checks_status_without_recreate(
    tmp_path: Path,
) -> None:
    case_data, state, trip_facts, user_inputs, expected = _load_fixture()
    backend = InMemoryAgenticPrecheckDraftStore(clock=lambda: FIXED_NOW)
    first_draft_port = CommitThenTimeoutDraftPort(backend)
    first_checkpoint_store = JsonAgenticPrecheckCheckpointStore(
        tmp_path,
        clock=lambda: FIXED_NOW,
    )
    first_kernel = AgenticPrecheckExecutionKernel(
        case_data=case_data,
        draft_port=first_draft_port,
        confirmed_trip_facts=trip_facts,
        checkpoint_store=first_checkpoint_store,
        session_id=SESSION_ID,
    )
    provider = RuleFirstZeroModelDecisionProvider()

    before_facts = _run_immediate(
        run_controlled_agentic_precheck_loop(
            state,
            decide=provider,
            kernel=first_kernel,
        )
    )
    fact_request = before_facts.state.pending_user_request
    assert fact_request is not None
    answered_facts = first_kernel.apply_combined_user_fact_response(
        before_facts.state,
        PendingUserFactResponse(
            request_id=fact_request.request_id,
            items=tuple(
                UserFactResponseItem.model_validate(item)
                for item in user_inputs["combined_fact_response"]
            ),
        ),
    )
    before_adjustment = _run_immediate(
        run_controlled_agentic_precheck_loop(
            answered_facts.state,
            decide=provider,
            kernel=first_kernel,
        )
    )
    adjustment_request = (
        before_adjustment.state.pending_adjustment_confirmation
    )
    assert adjustment_request is not None
    answered_adjustment = (
        first_kernel.apply_adjustment_confirmation_response(
            before_adjustment.state,
            AdjustmentConfirmationResponse(
                request_id=adjustment_request.request_id,
                accepted=user_inputs["adjustment_confirmation"][
                    "accepted"
                ],
            ),
        )
    )

    timed_out = _run_immediate(
        run_controlled_agentic_precheck_loop(
            answered_adjustment.state,
            decide=provider,
            kernel=first_kernel,
            budget=AgenticPrecheckLoopBudget(max_decisions=2),
        )
    )

    assert timed_out.loop_stop_reason == "decision_limit"
    assert timed_out.state.status == "operation_status_check"
    assert timed_out.state.draft_operation_id is not None
    operation_id = timed_out.state.draft_operation_id
    assert timed_out.state.draft_receipt is None
    assert first_draft_port.create_calls == 1
    assert first_draft_port.status_calls == 0
    assert backend.draft_count == 1
    saved_timeout = first_checkpoint_store.load(
        session_id=SESSION_ID,
        task_id=case_data.task_id,
    )
    assert saved_timeout is not None
    assert saved_timeout.state == timed_out.state

    restarted_checkpoint_store = JsonAgenticPrecheckCheckpointStore(
        tmp_path,
        clock=lambda: FIXED_NOW,
    )
    restored = restarted_checkpoint_store.load(
        session_id=SESSION_ID,
        task_id=case_data.task_id,
    )
    assert restored is not None
    assert restored.state.status == "operation_status_check"
    assert restored.state.draft_operation_id == operation_id
    restarted_draft_port = RestartedStatusOnlyDraftPort(backend)
    restarted_kernel = AgenticPrecheckExecutionKernel(
        case_data=case_data,
        draft_port=restarted_draft_port,
        confirmed_trip_facts=trip_facts,
        checkpoint_store=restarted_checkpoint_store,
        session_id=SESSION_ID,
    )
    recovery_provider = OperationStatusRecoveryDecisionProvider()

    completed = _run_immediate(
        run_controlled_agentic_precheck_loop(
            restored.state,
            decide=recovery_provider,
            kernel=restarted_kernel,
        )
    )

    assert recovery_provider.selected_actions == ["get_operation_status"]
    assert restarted_draft_port.create_calls == 0
    assert restarted_draft_port.status_calls == 1
    assert first_draft_port.create_calls == 1
    assert backend.draft_count == 1
    assert completed.loop_stop_reason == "business_terminal"
    assert completed.state.status == "completed"
    assert completed.state.business_outcome == "draft_created"
    assert completed.state.draft_operation_id == operation_id
    receipt = completed.state.draft_receipt
    assert receipt is not None
    assert receipt.operation_id == operation_id
    assert receipt.total_confirmable_amount_fen == expected[
        "total_confirmable_amount_fen"
    ]
    assert receipt.total_adjustment_amount_fen == expected[
        "total_adjustment_amount_fen"
    ]
    assert completed.usage.status_lookups == 1
    assert completed.usage.draft_creations == 0
    assert len(completed.trace_events) == 1
    assert completed.trace_events[0].tool_executed is True
    assert completed.trace_events[0].guard_outcome == "allowed"

    final_checkpoint = restarted_checkpoint_store.load(
        session_id=SESSION_ID,
        task_id=case_data.task_id,
    )
    assert final_checkpoint is not None
    assert final_checkpoint.state == completed.state
