from datetime import date, datetime, timezone

from app.models.material_check import (
    MaterialCheckRequest,
    VerifiedMaterialRule,
)
from app.models.operation_status import OperationStatusResult
from app.models.policy_lookup import PolicyLookupResult
from app.models.precheck_draft import ConfirmedTripFacts, DraftReceipt
from app.models.reimbursement_calculation import VerifiedNumericRule
from app.services.material_checker import check_materials
from app.services.travel_precheck_transitions import (
    record_adjustment_confirmation,
    record_calculation_result,
    record_confirmed_facts,
    record_draft_created,
    record_draft_timeout,
    record_material_result,
    record_operation_status,
    record_permission_denied,
    record_policy_result,
    record_tool_failure,
    start_travel_precheck,
)
from tests.test_precheck_precheck_draft_store import _draft_request


NOW = datetime(2026, 10, 22, 12, 0, tzinfo=timezone.utc)


def _facts() -> ConfirmedTripFacts:
    return ConfirmedTripFacts(
        traveler_role="合成岗位A",
        destination="示例城市",
        funding_type="示例经费",
        trip_start=date(2026, 10, 1),
        trip_end=date(2026, 10, 2),
        purpose="Precheck状态转换测试",
    )


def _verified_policy(task_id: str) -> PolicyLookupResult:
    request = _draft_request(task_id=task_id)
    material_citation = (
        request.material_result.requirements[0].source_citations[0]
    )
    numeric_citation = request.calculation_result.lines[0].citation
    return PolicyLookupResult(
        task_id=task_id,
        explanation_status="answered",
        answer_for_user="合成制度说明。",
        execution_status="verified",
        material_rules=(
            VerifiedMaterialRule(
                rule_id="RULE-material",
                required_material_codes=("lodging_invoice",),
                citation=material_citation,
            ),
        ),
        numeric_rules=(
            VerifiedNumericRule(
                rule_id="RULE-amount",
                category="lodging",
                limit_amount_fen=35_000,
                unit="per_night",
                citation=numeric_citation,
            ),
        ),
    )


def _state_at_calculation(task_id: str):
    request = _draft_request(task_id=task_id)
    state = start_travel_precheck(
        task_id=task_id,
        goal="draft_precheck",
        confirmed_facts=_facts(),
    )
    state = record_policy_result(state, _verified_policy(task_id))
    state = record_material_result(state, request.material_result)
    return state, request


def _state_at_draft_creation(task_id: str):
    state, request = _state_at_calculation(task_id)
    state = record_calculation_result(
        state,
        request.calculation_result,
    )
    return state, request


def _receipt(state) -> DraftReceipt:
    return DraftReceipt(
        draft_id="draft-transition-test",
        task_id=state.task_id,
        operation_id=state.operation_id,
        state_version=state.state_version,
        material_check_id=state.material_result.check_id,
        calculation_id=state.calculation_result.calculation_id,
        total_confirmable_amount_fen=(
            state.calculation_result.total_confirmable_amount_fen
        ),
        total_adjustment_amount_fen=(
            state.calculation_result.total_adjustment_amount_fen
        ),
        payload_hash="a" * 64,
        created_at=NOW,
    )


def test_missing_destination_waits_then_resumes_at_policy_lookup() -> None:
    state = start_travel_precheck(
        task_id="PRECHECK-02",
        goal="draft_precheck",
        missing_fields=("destination",),
    )

    assert state.phase == "collecting_facts"
    assert state.stop_reason == "awaiting_user_input"

    resumed = record_confirmed_facts(state, _facts())

    assert resumed.phase == "policy_lookup"
    assert resumed.stop_reason is None
    assert resumed.state_version == state.state_version + 1


def test_policy_only_answer_completes_without_executable_rules() -> None:
    state = start_travel_precheck(
        task_id="PRECHECK-01",
        goal="policy_query",
    )
    result = PolicyLookupResult(
        task_id=state.task_id,
        explanation_status="answered",
        answer_for_user="武汉住宿费标准为合成示例。",
        execution_status="not_requested",
    )

    completed = record_policy_result(state, result)

    assert completed.phase == "completed"
    assert completed.business_outcome == "policy_answered"


def test_verified_policy_advances_to_material_check() -> None:
    task_id = "transition-policy"
    state = start_travel_precheck(
        task_id=task_id,
        goal="draft_precheck",
        confirmed_facts=_facts(),
    )

    updated = record_policy_result(state, _verified_policy(task_id))

    assert updated.phase == "materials_check"


def test_policy_conflict_stops_for_human_review() -> None:
    state = start_travel_precheck(
        task_id="PRECHECK-09",
        goal="draft_precheck",
        confirmed_facts=_facts(),
    )
    conflict = PolicyLookupResult(
        task_id=state.task_id,
        explanation_status="conflict",
        detail_for_user="两个有效制度来源冲突。",
        execution_status="conflict_needs_review",
    )

    stopped = record_policy_result(state, conflict)

    assert stopped.phase == "stopped"
    assert stopped.business_outcome == "needs_review"
    assert stopped.stop_reason == "conflict_needs_review"


def test_incomplete_materials_complete_without_creating_draft() -> None:
    task_id = "PRECHECK-05"
    state = start_travel_precheck(
        task_id=task_id,
        goal="draft_precheck",
        confirmed_facts=_facts(),
    )
    policy = _verified_policy(task_id)
    state = record_policy_result(state, policy)
    missing = check_materials(
        MaterialCheckRequest(
            task_id=task_id,
            verified_rules=policy.material_rules,
        )
    )

    completed = record_material_result(state, missing)

    assert completed.phase == "completed"
    assert completed.business_outcome == "materials_incomplete"
    assert completed.draft_receipt is None


def test_complete_materials_advance_draft_goal_to_calculation() -> None:
    state, _ = _state_at_calculation("transition-materials")

    assert state.phase == "calculation"


def test_calculation_without_adjustment_generates_stable_operation_id() -> None:
    first_state, first_request = _state_at_calculation("PRECHECK-07")
    second_state, second_request = _state_at_calculation("PRECHECK-07")

    first = record_calculation_result(
        first_state, first_request.calculation_result
    )
    second = record_calculation_result(
        second_state, second_request.calculation_result
    )

    assert first.phase == "draft_creation"
    assert first.operation_id == second.operation_id
    assert first.operation_id.startswith("operation-")


def test_adjustment_waits_for_confirmation_then_advances() -> None:
    task_id = "PRECHECK-08"
    state, _ = _state_at_calculation(task_id)
    adjusted = _draft_request(
        task_id=task_id,
        claimed_amount_fen=80_000,
        adjustment_confirmed=True,
    )
    waiting = record_calculation_result(
        state,
        adjusted.calculation_result,
    )

    assert waiting.phase == "awaiting_confirmation"
    assert waiting.stop_reason == "awaiting_user_input"

    confirmed = record_adjustment_confirmation(waiting, confirmed=True)

    assert confirmed.phase == "draft_creation"
    assert confirmed.adjustment_confirmed
    assert confirmed.operation_id is not None


def test_declined_adjustment_finishes_without_draft() -> None:
    task_id = "transition-declined"
    state, _ = _state_at_calculation(task_id)
    adjusted = _draft_request(
        task_id=task_id,
        claimed_amount_fen=80_000,
        adjustment_confirmed=True,
    )
    waiting = record_calculation_result(
        state,
        adjusted.calculation_result,
    )

    declined = record_adjustment_confirmation(waiting, confirmed=False)

    assert declined.phase == "completed"
    assert declined.business_outcome == "adjustment_declined"
    assert declined.draft_receipt is None


def test_draft_success_completes_task() -> None:
    state, _ = _state_at_draft_creation("transition-success")

    completed = record_draft_created(state, _receipt(state))

    assert completed.phase == "completed"
    assert completed.business_outcome == "draft_created"
    assert completed.draft_attempts == 1


def test_timeout_completed_status_recovers_original_receipt() -> None:
    state, _ = _state_at_draft_creation("PRECHECK-10")
    receipt = _receipt(state)
    checking = record_draft_timeout(state)
    status = OperationStatusResult(
        operation_id=state.operation_id,
        status="completed",
        receipt=receipt,
        checked_at=NOW,
    )

    completed = record_operation_status(checking, status)

    assert completed.phase == "completed"
    assert completed.draft_receipt == receipt
    assert completed.draft_attempts == 1
    assert completed.status_checks == 1


def test_not_started_status_retries_with_same_operation_id() -> None:
    state, _ = _state_at_draft_creation("PRECHECK-11")
    operation_id = state.operation_id
    checking = record_draft_timeout(state)
    status = OperationStatusResult(
        operation_id=operation_id,
        status="not_started",
        checked_at=NOW,
    )

    retry = record_operation_status(checking, status)

    assert retry.phase == "draft_creation"
    assert retry.operation_id == operation_id
    assert retry.draft_attempts == 1


def test_in_progress_status_is_bounded_then_requires_review() -> None:
    state, _ = _state_at_draft_creation("transition-in-progress")
    checking = record_draft_timeout(state)
    status = OperationStatusResult(
        operation_id=state.operation_id,
        status="in_progress",
        checked_at=NOW,
    )

    checking = record_operation_status(checking, status)
    stopped = record_operation_status(checking, status)

    assert stopped.phase == "stopped"
    assert stopped.business_outcome == "needs_review"
    assert stopped.status_checks == 2


def test_unknown_status_fails_closed_for_human_review() -> None:
    state, _ = _state_at_draft_creation("transition-unknown")
    checking = record_draft_timeout(state)
    status = OperationStatusResult(
        operation_id=state.operation_id,
        status="unknown",
        checked_at=NOW,
    )

    stopped = record_operation_status(checking, status)

    assert stopped.phase == "stopped"
    assert stopped.stop_reason == "conflict_needs_review"


def test_tool_failure_and_permission_denial_are_explicit_terminal_states() -> None:
    failed = record_tool_failure(
        start_travel_precheck(task_id="PRECHECK-13", goal="policy_query"),
        "service_unavailable",
    )
    denied = record_permission_denied(
        start_travel_precheck(task_id="PRECHECK-14", goal="policy_query")
    )

    assert failed.stop_reason == "tool_failed"
    assert denied.stop_reason == "permission_denied"
