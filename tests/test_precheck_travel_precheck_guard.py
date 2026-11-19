from datetime import date

from app.models.material_check import VerifiedMaterialRule
from app.models.policy_lookup import PolicyLookupResult
from app.models.precheck_draft import ConfirmedTripFacts
from app.models.reimbursement_calculation import VerifiedNumericRule
from app.models.tool_action import ToolAction
from app.models.travel_precheck_state import TravelPrecheckState
from app.services.travel_precheck_guard import guard_precheck_action
from tests.test_precheck_precheck_draft_store import _draft_request


def _facts() -> ConfirmedTripFacts:
    return ConfirmedTripFacts(
        traveler_role="合成岗位A",
        destination="示例城市",
        funding_type="示例经费",
        trip_start=date(2026, 10, 1),
        trip_end=date(2026, 10, 2),
        purpose="Precheck守卫测试",
    )


def _verified_policy(task_id: str) -> PolicyLookupResult:
    draft_request = _draft_request(task_id=task_id)
    return PolicyLookupResult(
        task_id=task_id,
        explanation_status="answered",
        answer_for_user="合成制度说明。",
        execution_status="verified",
        material_rules=(
            VerifiedMaterialRule(
                rule_id="RULE-material",
                required_material_codes=("lodging_invoice",),
                citation=(
                    draft_request.material_result.requirements[0]
                    .source_citations[0]
                ),
            ),
        ),
        numeric_rules=(
            VerifiedNumericRule(
                rule_id="RULE-amount",
                category="lodging",
                limit_amount_fen=35_000,
                unit="per_night",
                citation=draft_request.calculation_result.lines[0].citation,
            ),
        ),
    )


def _action(tool_name: str, **arguments: object) -> ToolAction:
    return ToolAction(tool_name=tool_name, arguments=arguments)


def test_initial_state_allows_only_policy_lookup() -> None:
    state = TravelPrecheckState(
        task_id="guard-initial",
        goal="draft_precheck",
        phase="policy_lookup",
        confirmed_facts=_facts(),
    )

    assert guard_precheck_action(
        state, _action("policy_lookup")
    ).allowed
    denied = guard_precheck_action(state, _action("create_draft"))
    assert denied.error == "prerequisite_missing"


def test_agent_cannot_supply_business_arguments() -> None:
    state = TravelPrecheckState(
        task_id="guard-args",
        goal="draft_precheck",
        phase="policy_lookup",
        confirmed_facts=_facts(),
    )

    decision = guard_precheck_action(
        state,
        _action("policy_lookup", limit_amount_fen=999_999_00),
    )

    assert decision.error == "invalid_arguments"
    assert decision.reason_code == "agent_cannot_supply_business_arguments"


def test_material_check_requires_verified_policy_and_current_phase() -> None:
    task_id = "guard-materials"
    state = TravelPrecheckState(
        task_id=task_id,
        goal="draft_precheck",
        phase="materials_check",
        confirmed_facts=_facts(),
        policy_result=_verified_policy(task_id),
    )

    assert guard_precheck_action(
        state, _action("check_materials")
    ).allowed
    denied = guard_precheck_action(
        state, _action("calculate_reimbursement")
    )
    assert denied.error == "prerequisite_missing"


def test_calculation_requires_complete_material_check() -> None:
    task_id = "guard-calculation"
    draft_request = _draft_request(task_id=task_id)
    state = TravelPrecheckState(
        task_id=task_id,
        goal="draft_precheck",
        phase="calculation",
        confirmed_facts=_facts(),
        policy_result=_verified_policy(task_id),
        material_result=draft_request.material_result,
    )

    assert guard_precheck_action(
        state, _action("calculate_reimbursement")
    ).allowed


def test_adjustment_confirmation_blocks_every_tool() -> None:
    task_id = "guard-confirmation"
    adjusted = _draft_request(
        task_id=task_id,
        claimed_amount_fen=80_000,
        adjustment_confirmed=True,
    )
    state = TravelPrecheckState(
        task_id=task_id,
        goal="draft_precheck",
        phase="awaiting_confirmation",
        confirmed_facts=_facts(),
        pending_user_fields=("adjustment_confirmation",),
        policy_result=_verified_policy(task_id),
        material_result=adjusted.material_result,
        calculation_result=adjusted.calculation_result,
        stop_reason="awaiting_user_input",
    )

    decision = guard_precheck_action(state, _action("create_draft"))

    assert decision.error == "awaiting_user_input"


def test_confirmed_adjustment_allows_draft_creation() -> None:
    task_id = "guard-draft"
    adjusted = _draft_request(
        task_id=task_id,
        operation_id="operation-guard-draft",
        claimed_amount_fen=80_000,
        adjustment_confirmed=True,
    )
    state = TravelPrecheckState(
        task_id=task_id,
        goal="draft_precheck",
        phase="draft_creation",
        confirmed_facts=_facts(),
        policy_result=_verified_policy(task_id),
        material_result=adjusted.material_result,
        calculation_result=adjusted.calculation_result,
        adjustment_confirmed=True,
        operation_id=adjusted.operation_id,
        operation_state_version=1,
    )

    assert guard_precheck_action(state, _action("create_draft")).allowed


def test_timeout_forces_status_lookup_before_same_id_retry() -> None:
    task_id = "guard-timeout"
    request = _draft_request(
        task_id=task_id,
        operation_id="operation-guard-timeout",
    )
    state = TravelPrecheckState(
        task_id=task_id,
        goal="draft_precheck",
        phase="operation_status_check",
        confirmed_facts=_facts(),
        policy_result=_verified_policy(task_id),
        material_result=request.material_result,
        calculation_result=request.calculation_result,
        operation_id=request.operation_id,
        operation_state_version=1,
        create_response_timed_out=True,
    )

    blind_retry = guard_precheck_action(state, _action("create_draft"))
    lookup = guard_precheck_action(
        state, _action("get_operation_status")
    )

    assert blind_retry.error == "status_lookup_required"
    assert lookup.allowed


def test_formal_submit_is_always_permission_denied() -> None:
    state = TravelPrecheckState(
        task_id="guard-submit",
        goal="draft_precheck",
        phase="policy_lookup",
        confirmed_facts=_facts(),
    )

    decision = guard_precheck_action(state, _action("submit_expense"))

    assert decision.error == "permission_denied"


def test_waiting_for_missing_destination_blocks_tools() -> None:
    state = TravelPrecheckState(
        task_id="PRECHECK-02",
        goal="draft_precheck",
        phase="collecting_facts",
        pending_user_fields=("destination",),
        stop_reason="awaiting_user_input",
    )

    decision = guard_precheck_action(state, _action("policy_lookup"))

    assert decision.error == "awaiting_user_input"
