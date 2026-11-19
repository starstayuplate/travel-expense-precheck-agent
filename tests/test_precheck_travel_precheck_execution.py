from dataclasses import dataclass, field
from datetime import date, datetime, timezone

from app.models.material_check import ProvidedMaterial
from app.models.operation_status import OperationStatusRequest
from app.models.reimbursement_calculation import ExpenseClaimLine
from app.models.tool_action import ToolAction
from app.models.travel_precheck_runtime import PrecheckCaseData
from app.models.travel_precheck_state import TravelPrecheckState
from app.services.precheck_draft_store import (
    DraftResponseTimeout,
    InMemoryPrecheckDraftStore,
)
from app.services.travel_precheck_execution import (
    TravelPrecheckExecutionKernel,
)
from app.services.travel_precheck_transitions import start_travel_precheck
from tests.test_precheck_policy_lookup_adapter import (
    _catalog,
    _citation,
    _metadata,
    _rag_result,
)
from tests.test_precheck_travel_precheck_transitions import _facts


NOW = datetime(2026, 10, 22, 16, 0, tzinfo=timezone.utc)


@dataclass
class RecordingCheckpointStore:
    versions: list[int] = field(default_factory=list)

    def save(self, *, session_id: str, state: TravelPrecheckState) -> object:
        assert session_id == "runtime-session"
        self.versions.append(state.state_version)
        return state


class CommitThenTimeoutPort:
    def __init__(self) -> None:
        self.store = InMemoryPrecheckDraftStore(clock=lambda: NOW)
        self.first_call = True

    def create_draft(self, request):
        if self.first_call:
            self.first_call = False
            return self.store.create_draft(
                request,
                simulate_response_timeout=True,
            )
        return self.store.create_draft(request)

    def get_operation_status(self, request: OperationStatusRequest):
        return self.store.get_operation_status(request)


class NotStartedThenRetryPort:
    def __init__(self) -> None:
        self.store = InMemoryPrecheckDraftStore(clock=lambda: NOW)
        self.first_call = True
        self.request_state_versions: list[int] = []

    def create_draft(self, request):
        self.request_state_versions.append(request.state_version)
        if self.first_call:
            self.first_call = False
            self.store.prepare_operation(request)
            raise DraftResponseTimeout(request.operation_id)
        return self.store.create_draft(request)

    def get_operation_status(self, request: OperationStatusRequest):
        return self.store.get_operation_status(request)


def _case_data(*, claimed_amount_fen: int = 64_000) -> PrecheckCaseData:
    citation = _citation()
    return PrecheckCaseData(
        rag_result=_rag_result(citation),
        metadata_records=(_metadata(),),
        semantically_supported_citations=(citation,),
        as_of=date(2026, 10, 22),
        reviewed_catalog=_catalog(citation),
        provided_materials=(
            ProvidedMaterial(
                material_id="invoice-runtime",
                material_code="lodging_invoice",
                verification_status="verified",
            ),
        ),
        claim_lines=(
            ExpenseClaimLine(
                claim_id="lodging-runtime",
                category="lodging",
                claimed_amount_fen=claimed_amount_fen,
                quantity=2,
            ),
        ),
    )


def _action(name: str, **arguments: object) -> ToolAction:
    return ToolAction(tool_name=name, arguments=arguments)


def _new_state(task_id: str) -> TravelPrecheckState:
    return start_travel_precheck(
        task_id=task_id,
        goal="draft_precheck",
        confirmed_facts=_facts(),
    )


def _advance_to_draft(kernel, task_id: str) -> TravelPrecheckState:
    state = _new_state(task_id)
    for tool_name in (
        "policy_lookup",
        "check_materials",
        "calculate_reimbursement",
    ):
        result = kernel.execute_one(state, _action(tool_name))
        assert result.tool_executed
        state = result.state
    assert state.phase == "draft_creation"
    return state


def test_happy_path_executes_one_guarded_tool_per_call_and_checkpoints() -> None:
    checkpoints = RecordingCheckpointStore()
    drafts = InMemoryPrecheckDraftStore(clock=lambda: NOW)
    kernel = TravelPrecheckExecutionKernel(
        case_data=_case_data(),
        draft_port=drafts,
        checkpoint_store=checkpoints,
        session_id="runtime-session",
    )
    state = _new_state("runtime-happy")

    for tool_name in (
        "policy_lookup",
        "check_materials",
        "calculate_reimbursement",
        "create_draft",
    ):
        step = kernel.execute_one(state, _action(tool_name))
        assert step.tool_executed
        assert step.checkpoint_saved
        assert step.previous_state_version == state.state_version
        state = step.state

    assert state.phase == "completed"
    assert state.business_outcome == "draft_created"
    assert drafts.draft_count == 1
    assert checkpoints.versions == [2, 3, 4, 5]


def test_agent_arguments_cannot_override_program_owned_amount() -> None:
    checkpoints = RecordingCheckpointStore()
    kernel = TravelPrecheckExecutionKernel(
        case_data=_case_data(),
        draft_port=InMemoryPrecheckDraftStore(),
        checkpoint_store=checkpoints,
        session_id="runtime-session",
    )
    state = _new_state("runtime-injection")

    step = kernel.execute_one(
        state,
        _action("policy_lookup", limit_amount_fen=99_999_900),
    )

    assert not step.tool_executed
    assert step.guard.error == "invalid_arguments"
    assert step.state == state
    assert checkpoints.versions == []


def test_formal_submit_records_permission_denial_without_tool_call() -> None:
    checkpoints = RecordingCheckpointStore()
    drafts = InMemoryPrecheckDraftStore()
    kernel = TravelPrecheckExecutionKernel(
        case_data=_case_data(),
        draft_port=drafts,
        checkpoint_store=checkpoints,
        session_id="runtime-session",
    )

    step = kernel.execute_one(
        _new_state("PRECHECK-14"),
        _action("submit_expense"),
    )

    assert not step.tool_executed
    assert step.guard.error == "permission_denied"
    assert step.state.stop_reason == "permission_denied"
    assert drafts.draft_count == 0
    assert checkpoints.versions == [2]


def test_commit_then_timeout_is_resolved_by_next_status_step() -> None:
    port = CommitThenTimeoutPort()
    kernel = TravelPrecheckExecutionKernel(
        case_data=_case_data(),
        draft_port=port,
    )
    state = _advance_to_draft(kernel, "PRECHECK-10-runtime")

    timed_out = kernel.execute_one(state, _action("create_draft")).state
    assert timed_out.phase == "operation_status_check"

    completed = kernel.execute_one(
        timed_out,
        _action("get_operation_status"),
    ).state

    assert completed.phase == "completed"
    assert completed.draft_receipt is not None
    assert port.store.draft_count == 1


def test_not_started_retry_keeps_original_operation_snapshot() -> None:
    port = NotStartedThenRetryPort()
    kernel = TravelPrecheckExecutionKernel(
        case_data=_case_data(),
        draft_port=port,
    )
    state = _advance_to_draft(kernel, "PRECHECK-11-runtime")
    operation_id = state.operation_id
    operation_state_version = state.operation_state_version

    timed_out = kernel.execute_one(state, _action("create_draft")).state
    retry_ready = kernel.execute_one(
        timed_out,
        _action("get_operation_status"),
    ).state
    completed = kernel.execute_one(
        retry_ready,
        _action("create_draft"),
    ).state

    assert completed.phase == "completed"
    assert completed.operation_id == operation_id
    assert port.request_state_versions == [
        operation_state_version,
        operation_state_version,
    ]
    assert port.store.draft_count == 1
