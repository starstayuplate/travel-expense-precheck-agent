from copy import deepcopy

from pydantic import ValidationError
import pytest

from app.models.source_backed_agent_action import (
    SourceBackedCandidateSelection,
)
from app.models.source_backed_agent_loop import SourceBackedAgentLoopBudget
from app.models.source_backed_agent_state import (
    SourceBackedAgentState,
    SourceBackedWorkItemState,
    initialize_source_backed_agent_state,
)
from app.models.source_backed_material_check import (
    MaterialCheckIssue,
    SourceBackedMaterialCheckResult,
)
from app.models.source_backed_policy_lookup import (
    SourceBackedPolicyLookupResult,
)
from app.models.source_backed_precheck_input import (
    ExpenseInputCategory,
    SourceBackedPrecheckApplication,
)
from app.models.source_backed_reimbursement_calculation import (
    SourceBackedCalculationResult,
)
from app.models.source_backed_rule_catalog import SourceBackedRuleCatalog
from app.models.source_backed_user_input import (
    SourceBackedAdjustmentDecision,
    SourceBackedUserResponse,
    SourceBackedWorkItemInputUpdate,
)
from app.services.source_backed_agent_candidates import (
    enumerate_source_backed_agent_candidates,
)
from app.services.source_backed_agent_guard import (
    guard_source_backed_agent_selection,
)
from app.services.source_backed_agent_loop import run_source_backed_agent_loop
from app.services.source_backed_agent_execution import (
    SourceBackedAgentExecutionKernel,
)
from app.services.source_backed_precheck_draft_store import (
    InMemorySourceBackedDraftStore,
)
from app.services.source_backed_rule_catalog import (
    load_source_backed_rule_catalog,
)


def _payload() -> dict:
    return {
        "task_id": "PRECHECK-V2-AGENT-CASE",
        "as_of": "2026-10-23",
        "contains_real_personal_data": False,
        "traveler": {
            "traveler_category": "other",
            "funding_type": "other",
        },
        "trip": {
            "destination_province": "湖北省",
            "destination_city": "武汉市",
            "trip_start": "2026-11-10",
            "trip_end": "2026-11-12",
            "purpose": "参加技术交流活动",
            "scenario": "ordinary_business",
        },
        "transport": {
            "work_item_id": "ITEM-RAIL-01",
            "segments": [
                {
                    "segment_id": "SEG-OUTBOUND",
                    "transport_mode": "train",
                    "train_service_type": "high_speed_or_intercity_train",
                    "service_class": "second_class_seat",
                    "origin": "广州南",
                    "destination": "武汉",
                    "travel_date": "2026-11-10",
                    "claimed_amount_fen": 46350,
                    "ticket_type": "electronic_ticket",
                    "ticket_provided": True,
                }
            ],
        },
        "lodging": {
            "work_item_id": "ITEM-HOTEL-01",
            "city": "武汉市",
            "check_in": "2026-11-10",
            "check_out": "2026-11-12",
            "nights": 2,
            "room_count": 1,
            "occupant_count": 1,
            "claimed_amount_fen": 118000,
            "invoice_provided": True,
            "invoice_fields": {
                "dates_present": True,
                "occupant_count_present": True,
                "unit_price_present": True,
            },
            "itemized_bill_or_order_provided": False,
        },
        "meals": {
            "work_item_id": "ITEM-MEAL-01",
            "natural_days": 3,
            "claimed_amount_fen": 30000,
            "provided_meals": [
                {
                    "meal_date": "2026-11-11",
                    "meal_type": "lunch",
                    "provider": "organizer",
                }
            ],
        },
        "local_transport": {
            "work_item_id": "ITEM-TAXI-01",
            "reimbursement_method": "actual_expense",
            "claimed_amount_fen": 8600,
            "receipts": [
                {
                    "receipt_id": "TAXI-001",
                    "transport_mode": "taxi",
                    "travel_date": "2026-11-10",
                    "amount_fen": 8600,
                }
            ],
        },
        "materials": [],
    }


def _with_materials(payload: dict) -> dict:
    payload["materials"] = [
        {
            "material_id": "MAT-RAIL-001",
            "work_item_id": "ITEM-RAIL-01",
            "material_type": "transport_ticket",
            "present": True,
        },
        {
            "material_id": "MAT-HOTEL-001",
            "work_item_id": "ITEM-HOTEL-01",
            "material_type": "lodging_invoice",
            "present": True,
            "key_fields": [
                {"name": "dates_or_time", "value": True},
                {"name": "occupant_or_room_count", "value": True},
                {"name": "unit_price", "value": True},
            ],
        },
        {
            "material_id": "MAT-TAXI-001",
            "work_item_id": "ITEM-TAXI-01",
            "material_type": "local_transport_ticket",
            "present": True,
        },
    ]
    return payload


def _application(payload: dict | None = None) -> SourceBackedPrecheckApplication:
    return SourceBackedPrecheckApplication.model_validate(payload or _payload())


def _policy(
    application: SourceBackedPrecheckApplication,
    *rule_ids: str,
    ready: bool = True,
) -> SourceBackedPolicyLookupResult:
    return SourceBackedPolicyLookupResult(
        task_id=application.task_id,
        status="rules_ready" if ready else "human_review_required",
        retrieval_status="evidence_retrieved",
        question="当前工作项适用哪些规则？",
        matched_rule_ids=rule_ids,
        executable_rule_ids=rule_ids if ready else (),
        review_required_rule_ids=() if ready else rule_ids,
        reason_codes=() if ready else ("source_validity_unknown",),
    )


def _material(
    application: SourceBackedPrecheckApplication,
    *,
    work_item_id: str,
    category: ExpenseInputCategory,
    digit: str,
) -> SourceBackedMaterialCheckResult:
    return SourceBackedMaterialCheckResult(
        check_id=f"source-material-check-{digit * 20}",
        task_id=application.task_id,
        work_item_id=work_item_id,
        category=category,
        structural_status="complete",
        decision_status="material_ready",
        materials_allow_draft_entry=True,
        policy_lookup_status="rules_ready",
    )


def _calculation(
    application: SourceBackedPrecheckApplication,
    *,
    material: SourceBackedMaterialCheckResult,
    digit: str,
    claimed: int,
    adjustment: int = 0,
    rule_ids: tuple[str, ...] | None = None,
) -> SourceBackedCalculationResult:
    confirmable = claimed - adjustment
    executed_rule_ids = rule_ids or (f"RULE-TEST-{digit.upper()}",)
    return SourceBackedCalculationResult(
        calculation_id=f"source-calculation-{digit * 20}",
        task_id=application.task_id,
        work_item_id=material.work_item_id,
        category=material.category,
        material_check_id=material.check_id,
        status=(
            "calculated_adjustment_proposed"
            if adjustment
            else "calculated_no_adjustment"
        ),
        claimed_amount_fen=claimed,
        required_rule_ids=executed_rule_ids,
        executed_rule_ids=executed_rule_ids,
        formula_code="test_formula",
        formula_expression="claimed-adjustment",
        policy_limit_or_entitlement_fen=confirmable,
        deduction_fen=adjustment,
        proposed_confirmable_amount_fen=confirmable,
        proposed_adjustment_fen=adjustment,
        requires_user_confirmation=bool(adjustment),
    )


def _ready_item(
    application: SourceBackedPrecheckApplication,
    *,
    work_item_id: str,
    category: ExpenseInputCategory,
    digit: str,
    claimed: int,
    rule_ids: tuple[str, ...] | None = None,
) -> SourceBackedWorkItemState:
    material = _material(
        application,
        work_item_id=work_item_id,
        category=category,
        digit=digit,
    )
    calculation = _calculation(
        application,
        material=material,
        digit=digit,
        claimed=claimed,
        rule_ids=rule_ids,
    )
    return SourceBackedWorkItemState(
        work_item_id=work_item_id,
        category=category,
        material_policy_result=_policy(application, f"RULE-MATERIAL-{digit}"),
        material_result=material,
        calculation_policy_result=_policy(application, f"RULE-CALC-{digit}"),
        calculation_result=calculation,
        adjustment_status="not_required",
        disposition="ready_for_draft",
    )


def _all_ready_state(*, real_rules: bool = False) -> SourceBackedAgentState:
    application = _application()
    rules = {
        "transport": ("RULE-TRANSPORT-OTHER-FUNDS-OTHER",),
        "lodging": ("RULE-LODGING-OTHER-FUNDS-OTHER-CITIES",),
        "meals": (
            "RULE-MEAL-DAILY-ALLOWANCE",
            "RULE-NATURAL-DAYS-INCLUSIVE",
            "RULE-MEAL-COVERED-REGULAR-MEAL-DEDUCTION",
        ),
        "local_transport": ("RULE-LOCAL-TRANSPORT-METHOD-EXCLUSIVE",),
    }
    return SourceBackedAgentState(
        task_id=application.task_id,
        application=application,
        work_items=(
            _ready_item(
                application,
                work_item_id=application.transport.work_item_id,
                category="transport",
                digit="a",
                claimed=46350,
                rule_ids=rules["transport"] if real_rules else None,
            ),
            _ready_item(
                application,
                work_item_id=application.lodging.work_item_id,
                category="lodging",
                digit="b",
                claimed=118000,
                rule_ids=rules["lodging"] if real_rules else None,
            ),
            _ready_item(
                application,
                work_item_id=application.meals.work_item_id,
                category="meals",
                digit="c",
                claimed=30000,
                rule_ids=rules["meals"] if real_rules else None,
            ),
            _ready_item(
                application,
                work_item_id=application.local_transport.work_item_id,
                category="local_transport",
                digit="d",
                claimed=8600,
                rule_ids=rules["local_transport"] if real_rules else None,
            ),
        ),
    )


def _active_catalog_all_rules() -> SourceBackedRuleCatalog:
    raw = load_source_backed_rule_catalog().model_dump(mode="json")
    for source in raw["sources"]:
        source["policy_status"] = "declared_active"
        source["effective_date"] = source["effective_date"] or "2024-01-01"
    for group in (
        "transport_class_rules",
        "transport_actual_expense_rules",
        "lodging_limit_rules",
        "allowance_rules",
        "behavior_rules",
        "material_rules",
    ):
        for rule in raw[group]:
            rule["review"]["current_applicability_status"] = "verified_active"
    return SourceBackedRuleCatalog.model_validate(raw)


async def _ready_policy_lookup(request):
    return SourceBackedPolicyLookupResult(
        task_id=request.task_id,
        status="rules_ready",
        retrieval_status="evidence_retrieved",
        question=request.question,
        matched_rule_ids=request.requested_rule_ids,
        executable_rule_ids=request.requested_rule_ids,
        reason_codes=(),
    )


def _run_immediate(coroutine):
    try:
        coroutine.send(None)
    except StopIteration as stopped:
        return stopped.value
    coroutine.close()
    raise AssertionError("零I/O执行测试不应挂起")


def _candidate(
    state: SourceBackedAgentState,
    *,
    action_type: str,
    work_item_id: str | None = None,
    policy_purpose: str | None = None,
):
    return next(
        item
        for item in enumerate_source_backed_agent_candidates(
            state,
            catalog=_active_catalog_all_rules(),
        ).candidates
        if item.action_type == action_type
        and (
            work_item_id is None
            or item.target_work_item_ids == (work_item_id,)
        )
        and (
            policy_purpose is None
            or item.policy_purpose == policy_purpose
        )
    )


def _selection(candidate):
    return SourceBackedCandidateSelection(
        candidate_id=candidate.candidate_id,
        observed_state_version=candidate.state_version,
        reason_code=candidate.allowed_reason_codes[0],
    )


def test_initial_state_has_four_independent_legal_next_steps() -> None:
    state = initialize_source_backed_agent_state(_application())
    catalog = load_source_backed_rule_catalog()

    snapshot = enumerate_source_backed_agent_candidates(
        state,
        catalog=catalog,
    )

    assert len(snapshot.candidates) == 4
    assert {item.action_type for item in snapshot.candidates} == {
        "lookup_policy"
    }
    assert {item.policy_purpose for item in snapshot.candidates} == {
        "material_requirements"
    }
    assert {item.target_work_item_ids[0] for item in snapshot.candidates} == {
        "ITEM-RAIL-01",
        "ITEM-HOTEL-01",
        "ITEM-MEAL-01",
        "ITEM-TAXI-01",
    }
    assert all(item.requested_rule_ids for item in snapshot.candidates)


def test_material_and_calculation_policy_candidates_are_separate() -> None:
    initial = initialize_source_backed_agent_state(_application())
    catalog = load_source_backed_rule_catalog()
    rail = initial.work_items[0]
    material_rule_ids = tuple(
        rule.rule_id
        for rule in catalog.material_rules
        if rule.category == "transport"
    )
    checked_rail = rail.model_copy(
        update={
            "material_policy_result": _policy(
                initial.application,
                *material_rule_ids,
            ),
            "material_result": _material(
                initial.application,
                work_item_id=rail.work_item_id,
                category="transport",
                digit="1",
            ),
        }
    )
    state = initial.model_copy(
        update={
            "state_version": 2,
            "work_items": (checked_rail, *initial.work_items[1:]),
        }
    )

    snapshot = enumerate_source_backed_agent_candidates(state, catalog=catalog)
    rail_candidate = next(
        item
        for item in snapshot.candidates
        if item.target_work_item_ids == (rail.work_item_id,)
    )

    assert rail_candidate.action_type == "lookup_policy"
    assert rail_candidate.policy_purpose == "calculation_rules"
    assert rail_candidate.requested_rule_ids == (
        "RULE-TRANSPORT-OTHER-FUNDS-OTHER",
    )
    assert set(rail_candidate.requested_rule_ids).isdisjoint(material_rule_ids)


def test_lodging_material_lookup_only_requests_triggered_rules() -> None:
    catalog = load_source_backed_rule_catalog()
    complete_application = _application()
    complete = enumerate_source_backed_agent_candidates(
        initialize_source_backed_agent_state(complete_application),
        catalog=catalog,
    )
    complete_lodging = next(
        item
        for item in complete.candidates
        if item.target_work_item_ids == (complete_application.lodging.work_item_id,)
    )

    assert complete_lodging.requested_rule_ids == (
        "RULE-MATERIAL-LODGING-INVOICE",
    )

    payload = _payload()
    payload["lodging"]["invoice_fields"]["unit_price_present"] = False
    incomplete_application = _application(payload)
    incomplete = enumerate_source_backed_agent_candidates(
        initialize_source_backed_agent_state(incomplete_application),
        catalog=catalog,
    )
    incomplete_lodging = next(
        item
        for item in incomplete.candidates
        if item.target_work_item_ids == (incomplete_application.lodging.work_item_id,)
    )

    assert set(incomplete_lodging.requested_rule_ids) == {
        "RULE-MATERIAL-LODGING-INVOICE",
        "RULE-MATERIAL-LODGING-DETAIL-FALLBACK",
    }
    assert "RULE-MATERIAL-SPECIAL-APPROVAL" not in (
        incomplete_lodging.requested_rule_ids
    )


def test_missing_train_type_requests_fact_before_calculation_policy() -> None:
    payload = _payload()
    del payload["transport"]["segments"][0]["train_service_type"]
    application = _application(payload)
    initial = initialize_source_backed_agent_state(application)
    catalog = load_source_backed_rule_catalog()
    rail = initial.work_items[0]
    material_rule_ids = tuple(
        rule.rule_id
        for rule in catalog.material_rules
        if rule.category == "transport"
    )
    checked_rail = rail.model_copy(
        update={
            "material_policy_result": _policy(application, *material_rule_ids),
            "material_result": _material(
                application,
                work_item_id=rail.work_item_id,
                category="transport",
                digit="1",
            ),
        }
    )
    state = initial.model_copy(
        update={
            "state_version": 2,
            "work_items": (checked_rail, *initial.work_items[1:]),
        }
    )

    snapshot = enumerate_source_backed_agent_candidates(state, catalog=catalog)
    rail_actions = [
        item
        for item in snapshot.candidates
        if rail.work_item_id in item.target_work_item_ids
    ]

    assert len(rail_actions) == 1
    assert rail_actions[0].action_type == "request_user_input"
    assert rail_actions[0].user_input_kind == "missing_structured_fact"


def test_unknown_source_validity_routes_to_human_review_not_material_check() -> None:
    initial = initialize_source_backed_agent_state(_application())
    rail = initial.work_items[0]
    blocked = rail.model_copy(
        update={
            "material_policy_result": _policy(
                initial.application,
                "RULE-MATERIAL-TRANSPORT-TICKET",
                ready=False,
            )
        }
    )
    state = initial.model_copy(
        update={"work_items": (blocked, *initial.work_items[1:])}
    )

    snapshot = enumerate_source_backed_agent_candidates(
        state,
        catalog=load_source_backed_rule_catalog(),
    )
    rail_actions = {
        item.action_type
        for item in snapshot.candidates
        if item.target_work_item_ids == (rail.work_item_id,)
    }

    assert rail_actions == {"request_human_review"}
    assert "check_materials" not in rail_actions


def test_unconfirmed_adjustment_prevents_draft_candidate() -> None:
    ready = _all_ready_state()
    lodging = ready.work_items[1]
    calculation = _calculation(
        ready.application,
        material=lodging.material_result,
        digit="b",
        claimed=118000,
        adjustment=38000,
    )
    pending_lodging = lodging.model_copy(
        update={
            "calculation_result": calculation,
            "adjustment_status": "pending_confirmation",
            "disposition": "active",
        }
    )
    state = ready.model_copy(
        update={
            "state_version": 2,
            "work_items": (
                ready.work_items[0],
                pending_lodging,
                *ready.work_items[2:],
            ),
        }
    )

    snapshot = enumerate_source_backed_agent_candidates(
        state,
        catalog=load_source_backed_rule_catalog(),
    )

    assert "create_draft" not in {item.action_type for item in snapshot.candidates}
    confirmation = next(
        item
        for item in snapshot.candidates
        if item.action_type == "request_user_input"
    )
    assert confirmation.target_work_item_ids == ("ITEM-HOTEL-01",)
    assert confirmation.user_input_kind == "adjustment_confirmation"


def test_all_ready_items_expose_only_create_draft() -> None:
    state = _all_ready_state()

    snapshot = enumerate_source_backed_agent_candidates(
        state,
        catalog=load_source_backed_rule_catalog(),
    )

    assert [item.action_type for item in snapshot.candidates] == ["create_draft"]
    assert snapshot.candidates[0].target_work_item_ids == (
        "ITEM-HOTEL-01",
        "ITEM-MEAL-01",
        "ITEM-RAIL-01",
        "ITEM-TAXI-01",
    )


def test_single_submitted_ready_item_can_create_package_draft() -> None:
    payload = _payload()
    payload["submitted_work_item_ids"] = ["ITEM-RAIL-01"]
    application = _application(payload)
    state = SourceBackedAgentState(
        task_id=application.task_id,
        application=application,
        work_items=(
            _ready_item(
                application,
                work_item_id="ITEM-RAIL-01",
                category="transport",
                digit="a",
                claimed=46350,
            ),
        ),
    )

    snapshot = enumerate_source_backed_agent_candidates(
        state,
        catalog=load_source_backed_rule_catalog(),
    )

    assert [item.action_type for item in snapshot.candidates] == ["create_draft"]
    assert snapshot.candidates[0].target_work_item_ids == ("ITEM-RAIL-01",)


def test_candidate_order_and_ids_are_stable_for_same_snapshot() -> None:
    state = initialize_source_backed_agent_state(_application())
    reordered = state.model_copy(
        update={"work_items": tuple(reversed(state.work_items))}
    )
    catalog = load_source_backed_rule_catalog()

    first = enumerate_source_backed_agent_candidates(state, catalog=catalog)
    second = enumerate_source_backed_agent_candidates(reordered, catalog=catalog)

    assert first == second
    assert len({item.candidate_id for item in first.candidates}) == 4


def test_operation_recovery_state_exposes_only_status_lookup() -> None:
    initial = initialize_source_backed_agent_state(_application())
    state = initial.model_copy(
        update={
            "status": "operation_status_check",
            "draft_operation_id": "operation-v2-timeout-01",
        }
    )

    snapshot = enumerate_source_backed_agent_candidates(
        state,
        catalog=load_source_backed_rule_catalog(),
    )

    assert len(snapshot.candidates) == 1
    assert snapshot.candidates[0].action_type == "get_operation_status"
    assert snapshot.candidates[0].target_work_item_ids == ()


def test_guard_accepts_current_candidate_and_rejects_forgery() -> None:
    state = initialize_source_backed_agent_state(_application())
    catalog = load_source_backed_rule_catalog()
    candidate = enumerate_source_backed_agent_candidates(
        state,
        catalog=catalog,
    ).candidates[0]

    accepted = guard_source_backed_agent_selection(
        state,
        SourceBackedCandidateSelection(
            candidate_id=candidate.candidate_id,
            observed_state_version=state.state_version,
            reason_code="advance_unblocked_item",
        ),
        catalog=catalog,
    )
    stale = guard_source_backed_agent_selection(
        state,
        SourceBackedCandidateSelection(
            candidate_id=candidate.candidate_id,
            observed_state_version=2,
            reason_code="advance_unblocked_item",
        ),
        catalog=catalog,
    )
    unknown = guard_source_backed_agent_selection(
        state,
        SourceBackedCandidateSelection(
            candidate_id="source-cand-000000000000000000000000",
            observed_state_version=1,
            reason_code="advance_unblocked_item",
        ),
        catalog=catalog,
    )
    invalid_reason = guard_source_backed_agent_selection(
        state,
        SourceBackedCandidateSelection(
            candidate_id=candidate.candidate_id,
            observed_state_version=1,
            reason_code="complete_package_draft",
        ),
        catalog=catalog,
    )

    assert accepted.allowed is True
    assert accepted.candidate == candidate
    assert stale.error == "stale_state"
    assert unknown.error == "unknown_candidate"
    assert invalid_reason.error == "invalid_reason"


def test_state_rejects_calculation_policy_before_material_check() -> None:
    initial = initialize_source_backed_agent_state(_application())
    rail_payload = initial.work_items[0].model_dump()
    rail_payload["calculation_policy_result"] = _policy(
        initial.application,
        "RULE-TRANSPORT-OTHER-FUNDS-OTHER",
    ).model_dump()

    with pytest.raises(ValidationError, match="材料检查前"):
        SourceBackedWorkItemState.model_validate(rail_payload)


def test_execution_kernel_advances_one_rail_item_through_three_tools() -> None:
    application = _application(_with_materials(_payload()))
    state = initialize_source_backed_agent_state(application)
    catalog = _active_catalog_all_rules()
    kernel = SourceBackedAgentExecutionKernel(
        catalog=catalog,
        policy_lookup=_ready_policy_lookup,
    )
    untouched_before = state.work_items[1:]

    lookup_material = _candidate(
        state,
        action_type="lookup_policy",
        work_item_id="ITEM-RAIL-01",
        policy_purpose="material_requirements",
    )
    step = _run_immediate(kernel.execute_one(state, _selection(lookup_material)))
    state = step.state
    assert state.state_version == 2
    assert step.tool_executed is True
    assert state.work_items[0].material_policy_result is not None

    check = _candidate(
        state,
        action_type="check_materials",
        work_item_id="ITEM-RAIL-01",
    )
    step = _run_immediate(kernel.execute_one(state, _selection(check)))
    state = step.state
    assert state.state_version == 3
    assert state.work_items[0].material_result is not None
    assert state.work_items[0].material_result.decision_status == "material_ready"

    lookup_calculation = _candidate(
        state,
        action_type="lookup_policy",
        work_item_id="ITEM-RAIL-01",
        policy_purpose="calculation_rules",
    )
    step = _run_immediate(
        kernel.execute_one(state, _selection(lookup_calculation))
    )
    state = step.state
    assert state.state_version == 4
    assert state.work_items[0].calculation_policy_result is not None

    calculate = _candidate(
        state,
        action_type="calculate_reimbursement",
        work_item_id="ITEM-RAIL-01",
    )
    step = _run_immediate(kernel.execute_one(state, _selection(calculate)))
    state = step.state
    rail = state.work_items[0]
    assert state.state_version == 5
    assert rail.calculation_result is not None
    assert rail.calculation_result.proposed_confirmable_amount_fen == 46350
    assert rail.adjustment_status == "not_required"
    assert rail.disposition == "ready_for_draft"
    assert state.work_items[1:] == untouched_before


def test_execution_kernel_turns_missing_fact_candidate_into_pending_request() -> None:
    payload = _with_materials(_payload())
    del payload["transport"]["segments"][0]["train_service_type"]
    application = _application(payload)
    initial = initialize_source_backed_agent_state(application)
    catalog = _active_catalog_all_rules()
    material_rules = tuple(
        rule.rule_id
        for rule in catalog.material_rules
        if rule.category == "transport"
    )
    rail = initial.work_items[0].model_copy(
        update={
            "material_policy_result": _policy(application, *material_rules),
            "material_result": _material(
                application,
                work_item_id="ITEM-RAIL-01",
                category="transport",
                digit="1",
            ),
        }
    )
    state = SourceBackedAgentState.model_validate(
        {
            **initial.model_dump(),
            "work_items": (rail, *initial.work_items[1:]),
        }
    )
    kernel = SourceBackedAgentExecutionKernel(
        catalog=catalog,
        policy_lookup=_ready_policy_lookup,
    )
    candidate = next(
        item
        for item in enumerate_source_backed_agent_candidates(
            state,
            catalog=catalog,
        ).candidates
        if item.action_type == "request_user_input"
        and item.target_work_item_ids == ("ITEM-RAIL-01",)
    )

    step = _run_immediate(kernel.execute_one(state, _selection(candidate)))

    assert step.tool_executed is False
    assert step.state.state_version == state.state_version + 1
    assert step.state.status == "awaiting_user_input"
    assert step.state.pending_user_request is not None
    assert step.state.pending_user_request.input_kind == "missing_structured_fact"


def test_execution_kernel_routes_governance_block_to_human_review() -> None:
    initial = initialize_source_backed_agent_state(_application())
    rail = initial.work_items[0].model_copy(
        update={
            "material_policy_result": _policy(
                initial.application,
                "RULE-MATERIAL-TRANSPORT-TICKET",
                ready=False,
            )
        }
    )
    state = SourceBackedAgentState.model_validate(
        {
            **initial.model_dump(),
            "work_items": (rail, *initial.work_items[1:]),
        }
    )
    catalog = load_source_backed_rule_catalog()
    kernel = SourceBackedAgentExecutionKernel(
        catalog=catalog,
        policy_lookup=_ready_policy_lookup,
    )
    candidate = next(
        item
        for item in enumerate_source_backed_agent_candidates(
            state,
            catalog=catalog,
        ).candidates
        if item.action_type == "request_human_review"
        and item.target_work_item_ids == ("ITEM-RAIL-01",)
    )

    step = _run_immediate(kernel.execute_one(state, _selection(candidate)))

    assert step.tool_executed is False
    assert step.state.status == "active"
    assert step.state.work_items[0].disposition == "human_review"
    remaining_lookup_targets = {
        item.target_work_item_ids
        for item in enumerate_source_backed_agent_candidates(
            step.state,
            catalog=catalog,
        ).candidates
        if item.action_type == "lookup_policy"
    }
    assert remaining_lookup_targets == {
        ("ITEM-HOTEL-01",),
        ("ITEM-MEAL-01",),
        ("ITEM-TAXI-01",),
    }


def test_draft_timeout_is_recovered_by_status_without_duplicate_write() -> None:
    state = _all_ready_state(real_rules=True)
    catalog = _active_catalog_all_rules()
    store = InMemorySourceBackedDraftStore()
    kernel = SourceBackedAgentExecutionKernel(
        catalog=catalog,
        policy_lookup=_ready_policy_lookup,
        draft_port=store,
    )
    create = _candidate(state, action_type="create_draft")

    timed_out = _run_immediate(
        kernel.execute_one(
            state,
            _selection(create),
            simulate_draft_response_timeout=True,
        )
    )

    assert timed_out.state.state_version == state.state_version + 1
    assert timed_out.state.status == "operation_status_check"
    assert timed_out.state.draft_operation_id is not None
    assert store.draft_count == 1

    status_candidate = _candidate(
        timed_out.state,
        action_type="get_operation_status",
    )
    recovered = _run_immediate(
        kernel.execute_one(
            timed_out.state,
            _selection(status_candidate),
        )
    )

    assert recovered.state.state_version == state.state_version + 2
    assert recovered.state.status == "completed"
    assert recovered.state.draft is None
    assert recovered.state.draft_receipt is not None
    assert recovered.state.draft_receipt.total_claimed_amount_fen == 202950
    assert all(
        item.disposition == "included_in_draft"
        for item in recovered.state.work_items
    )
    assert store.draft_count == 1


def test_execution_kernel_does_not_apply_stale_selection() -> None:
    state = initialize_source_backed_agent_state(_application())
    catalog = _active_catalog_all_rules()
    kernel = SourceBackedAgentExecutionKernel(
        catalog=catalog,
        policy_lookup=_ready_policy_lookup,
    )
    candidate = _candidate(
        state,
        action_type="lookup_policy",
        work_item_id="ITEM-RAIL-01",
        policy_purpose="material_requirements",
    )
    stale = SourceBackedCandidateSelection(
        candidate_id=candidate.candidate_id,
        observed_state_version=state.state_version + 1,
        reason_code=candidate.allowed_reason_codes[0],
    )

    result = _run_immediate(kernel.execute_one(state, stale))

    assert result.action_applied is False
    assert result.tool_executed is False
    assert result.guard.error == "stale_state"
    assert result.state is state


def test_user_can_supply_only_the_requested_train_type_and_resume() -> None:
    payload = _with_materials(_payload())
    del payload["transport"]["segments"][0]["train_service_type"]
    application = _application(payload)
    initial = initialize_source_backed_agent_state(application)
    material = _material(
        application,
        work_item_id="ITEM-RAIL-01",
        category="transport",
        digit="1",
    )
    rail = initial.work_items[0].model_copy(
        update={
            "material_policy_result": _policy(
                application,
                "RULE-MATERIAL-TRANSPORT-TICKET",
            ),
            "material_result": material,
        }
    )
    state = SourceBackedAgentState.model_validate(
        {
            **initial.model_dump(),
            "work_items": (rail, *initial.work_items[1:]),
        }
    )
    kernel = SourceBackedAgentExecutionKernel(
        catalog=_active_catalog_all_rules(),
        policy_lookup=_ready_policy_lookup,
    )
    request = _candidate(
        state,
        action_type="request_user_input",
        work_item_id="ITEM-RAIL-01",
    )
    paused = _run_immediate(kernel.execute_one(state, _selection(request))).state
    replacement = paused.application.transport.model_dump()
    replacement["segments"][0]["train_service_type"] = (
        "high_speed_or_intercity_train"
    )
    response = SourceBackedUserResponse(
        request_id=paused.pending_user_request.request_id,
        input_updates=(
            SourceBackedWorkItemInputUpdate(
                work_item_id="ITEM-RAIL-01",
                category="transport",
                replacement_expense=replacement,
            ),
        ),
    )

    resumed = kernel.apply_user_response(paused, response)

    resumed_rail = resumed.work_items[0]
    assert resumed.state_version == paused.state_version + 1
    assert resumed.status == "active"
    assert resumed.pending_user_request is None
    assert (
        resumed.application.transport.segments[0].train_service_type
        == "high_speed_or_intercity_train"
    )
    assert resumed_rail.material_result == material
    assert resumed_rail.calculation_policy_result is None
    assert resumed_rail.calculation_result is None
    _candidate(
        resumed,
        action_type="lookup_policy",
        work_item_id="ITEM-RAIL-01",
        policy_purpose="calculation_rules",
    )


def test_train_type_response_cannot_change_the_claimed_amount() -> None:
    payload = _with_materials(_payload())
    del payload["transport"]["segments"][0]["train_service_type"]
    application = _application(payload)
    initial = initialize_source_backed_agent_state(application)
    rail = initial.work_items[0].model_copy(
        update={
            "material_policy_result": _policy(
                application,
                "RULE-MATERIAL-TRANSPORT-TICKET",
            ),
            "material_result": _material(
                application,
                work_item_id="ITEM-RAIL-01",
                category="transport",
                digit="1",
            ),
        }
    )
    state = SourceBackedAgentState.model_validate(
        {
            **initial.model_dump(),
            "work_items": (rail, *initial.work_items[1:]),
        }
    )
    kernel = SourceBackedAgentExecutionKernel(
        catalog=_active_catalog_all_rules(),
        policy_lookup=_ready_policy_lookup,
    )
    request = _candidate(
        state,
        action_type="request_user_input",
        work_item_id="ITEM-RAIL-01",
    )
    paused = _run_immediate(kernel.execute_one(state, _selection(request))).state
    replacement = paused.application.transport.model_dump()
    replacement["segments"][0]["train_service_type"] = (
        "high_speed_or_intercity_train"
    )
    replacement["segments"][0]["claimed_amount_fen"] += 1
    response = SourceBackedUserResponse(
        request_id=paused.pending_user_request.request_id,
        input_updates=(
            SourceBackedWorkItemInputUpdate(
                work_item_id="ITEM-RAIL-01",
                category="transport",
                replacement_expense=replacement,
            ),
        ),
    )

    with pytest.raises(ValueError, match="不能修改其他交通事实"):
        kernel.apply_user_response(paused, response)


def test_undecided_local_transport_response_rechecks_new_receipts() -> None:
    payload = _with_materials(_payload())
    payload["local_transport"] = {
        "work_item_id": "ITEM-TAXI-01",
        "reimbursement_method": "undecided",
        "claimed_amount_fen": 0,
        "receipts": [],
    }
    application = _application(payload)
    initial = initialize_source_backed_agent_state(application)
    local = initial.work_items[3].model_copy(
        update={
            "material_policy_result": _policy(
                application,
                "RULE-MATERIAL-LOCAL-ACTUAL",
            ),
            "material_result": _material(
                application,
                work_item_id="ITEM-TAXI-01",
                category="local_transport",
                digit="4",
            ),
        }
    )
    state = SourceBackedAgentState.model_validate(
        {
            **initial.model_dump(),
            "work_items": (*initial.work_items[:3], local),
        }
    )
    kernel = SourceBackedAgentExecutionKernel(
        catalog=_active_catalog_all_rules(),
        policy_lookup=_ready_policy_lookup,
    )
    request = _candidate(
        state,
        action_type="request_user_input",
        work_item_id="ITEM-TAXI-01",
    )
    paused = _run_immediate(kernel.execute_one(state, _selection(request))).state
    replacement = paused.application.local_transport.model_dump()
    replacement.update(
        {
            "reimbursement_method": "actual_expense",
            "claimed_amount_fen": 8600,
            "receipts": [
                {
                    "receipt_id": "TAXI-001",
                    "transport_mode": "taxi",
                    "travel_date": "2026-11-10",
                    "amount_fen": 8600,
                }
            ],
        }
    )
    response = SourceBackedUserResponse(
        request_id=paused.pending_user_request.request_id,
        input_updates=(
            SourceBackedWorkItemInputUpdate(
                work_item_id="ITEM-TAXI-01",
                category="local_transport",
                replacement_expense=replacement,
            ),
        ),
    )

    resumed = kernel.apply_user_response(paused, response)

    assert resumed.application.local_transport.reimbursement_method == (
        "actual_expense"
    )
    assert resumed.work_items[3].material_policy_result is not None
    assert resumed.work_items[3].material_result is None
    _candidate(
        resumed,
        action_type="check_materials",
        work_item_id="ITEM-TAXI-01",
    )


def test_material_supplement_replaces_only_the_target_material_set() -> None:
    application = _application(_with_materials(_payload()))
    initial = initialize_source_backed_agent_state(application)
    missing = SourceBackedMaterialCheckResult(
        check_id="source-material-check-11111111111111111111",
        task_id=application.task_id,
        work_item_id="ITEM-RAIL-01",
        category="transport",
        structural_status="incomplete",
        decision_status="blocked_missing_materials",
        materials_allow_draft_entry=False,
        policy_lookup_status="rules_ready",
        issues=(
            MaterialCheckIssue(
                code="missing_required_material",
                severity="blocking",
                rule_id="RULE-MATERIAL-TRANSPORT-TICKET",
            ),
        ),
    )
    rail = initial.work_items[0].model_copy(
        update={
            "material_policy_result": _policy(
                application,
                "RULE-MATERIAL-TRANSPORT-TICKET",
            ),
            "material_result": missing,
        }
    )
    state = SourceBackedAgentState.model_validate(
        {
            **initial.model_dump(),
            "work_items": (rail, *initial.work_items[1:]),
        }
    )
    kernel = SourceBackedAgentExecutionKernel(
        catalog=_active_catalog_all_rules(),
        policy_lookup=_ready_policy_lookup,
    )
    request = _candidate(
        state,
        action_type="request_user_input",
        work_item_id="ITEM-RAIL-01",
    )
    paused = _run_immediate(kernel.execute_one(state, _selection(request))).state
    untouched_materials = tuple(
        item
        for item in paused.application.materials
        if item.work_item_id != "ITEM-RAIL-01"
    )
    response = SourceBackedUserResponse(
        request_id=paused.pending_user_request.request_id,
        input_updates=(
            SourceBackedWorkItemInputUpdate(
                work_item_id="ITEM-RAIL-01",
                category="transport",
                replacement_expense=paused.application.transport,
                replacement_materials=(
                    {
                        "material_id": "MAT-RAIL-NEW",
                        "work_item_id": "ITEM-RAIL-01",
                        "material_type": "transport_ticket",
                        "present": True,
                    },
                ),
            ),
        ),
    )

    resumed = kernel.apply_user_response(paused, response)

    rail_materials = tuple(
        item
        for item in resumed.application.materials
        if item.work_item_id == "ITEM-RAIL-01"
    )
    other_materials = tuple(
        item
        for item in resumed.application.materials
        if item.work_item_id != "ITEM-RAIL-01"
    )
    assert [item.material_id for item in rail_materials] == ["MAT-RAIL-NEW"]
    assert other_materials == untouched_materials
    assert resumed.work_items[0].material_result is None
    assert resumed.work_items[1:] == paused.work_items[1:]
    _candidate(
        resumed,
        action_type="check_materials",
        work_item_id="ITEM-RAIL-01",
    )


@pytest.mark.parametrize(
    ("accepted", "expected_status", "expected_disposition"),
    (
        (True, "active", "ready_for_draft"),
        (False, "human_review", "human_review"),
    ),
)
def test_adjustment_response_is_bound_to_exact_calculation(
    accepted: bool,
    expected_status: str,
    expected_disposition: str,
) -> None:
    state = _all_ready_state()
    lodging = state.work_items[1]
    calculation = _calculation(
        state.application,
        material=lodging.material_result,
        digit="b",
        claimed=118000,
        adjustment=18000,
    )
    lodging = lodging.model_copy(
        update={
            "calculation_result": calculation,
            "adjustment_status": "pending_confirmation",
            "disposition": "active",
        }
    )
    state = SourceBackedAgentState.model_validate(
        {
            **state.model_dump(),
            "work_items": (
                state.work_items[0],
                lodging,
                *state.work_items[2:],
            ),
        }
    )
    kernel = SourceBackedAgentExecutionKernel(
        catalog=_active_catalog_all_rules(),
        policy_lookup=_ready_policy_lookup,
    )
    request = _candidate(
        state,
        action_type="request_user_input",
        work_item_id="ITEM-HOTEL-01",
    )
    paused = _run_immediate(kernel.execute_one(state, _selection(request))).state
    response = SourceBackedUserResponse(
        request_id=paused.pending_user_request.request_id,
        adjustment_decisions=(
            SourceBackedAdjustmentDecision(
                work_item_id="ITEM-HOTEL-01",
                calculation_id=calculation.calculation_id,
                proposed_adjustment_fen=18000,
                accepted=accepted,
            ),
        ),
    )

    resumed = kernel.apply_user_response(paused, response)

    resumed_lodging = resumed.work_items[1]
    assert resumed.status == expected_status
    assert resumed_lodging.disposition == expected_disposition
    assert resumed_lodging.adjustment_status == (
        "accepted" if accepted else "declined"
    )
    if accepted:
        assert resumed_lodging.adjustment_confirmation is not None
        _candidate(resumed, action_type="create_draft")
    else:
        assert resumed_lodging.adjustment_confirmation is None
        assert not enumerate_source_backed_agent_candidates(
            resumed,
            catalog=_active_catalog_all_rules(),
        ).candidates


def test_stale_or_mismatched_adjustment_response_is_rejected() -> None:
    state = _all_ready_state()
    lodging = state.work_items[1]
    calculation = _calculation(
        state.application,
        material=lodging.material_result,
        digit="b",
        claimed=118000,
        adjustment=18000,
    )
    lodging = lodging.model_copy(
        update={
            "calculation_result": calculation,
            "adjustment_status": "pending_confirmation",
            "disposition": "active",
        }
    )
    state = SourceBackedAgentState.model_validate(
        {
            **state.model_dump(),
            "work_items": (
                state.work_items[0],
                lodging,
                *state.work_items[2:],
            ),
        }
    )
    kernel = SourceBackedAgentExecutionKernel(
        catalog=_active_catalog_all_rules(),
        policy_lookup=_ready_policy_lookup,
    )
    request = _candidate(
        state,
        action_type="request_user_input",
        work_item_id="ITEM-HOTEL-01",
    )
    paused = _run_immediate(kernel.execute_one(state, _selection(request))).state

    stale = SourceBackedUserResponse(
        request_id="source-user-00000000000000000000",
        adjustment_decisions=(
            SourceBackedAdjustmentDecision(
                work_item_id="ITEM-HOTEL-01",
                calculation_id=calculation.calculation_id,
                proposed_adjustment_fen=18000,
                accepted=True,
            ),
        ),
    )
    with pytest.raises(ValueError, match="不属于当前请求"):
        kernel.apply_user_response(paused, stale)

    mismatched = SourceBackedUserResponse(
        request_id=paused.pending_user_request.request_id,
        adjustment_decisions=(
            SourceBackedAdjustmentDecision(
                work_item_id="ITEM-HOTEL-01",
                calculation_id=calculation.calculation_id,
                proposed_adjustment_fen=17000,
                accepted=True,
            ),
        ),
    )
    with pytest.raises(ValueError, match="计算ID或金额不一致"):
        kernel.apply_user_response(paused, mismatched)


def test_loop_decision_can_choose_among_four_legal_next_steps() -> None:
    state = initialize_source_backed_agent_state(
        _application(_with_materials(_payload()))
    )
    catalog = _active_catalog_all_rules()
    kernel = SourceBackedAgentExecutionKernel(
        catalog=catalog,
        policy_lookup=_ready_policy_lookup,
    )
    contexts = []

    def decide(context):
        contexts.append(context)
        candidate = next(
            item
            for item in context.candidate_snapshot.candidates
            if item.action_type == "lookup_policy"
            and item.target_work_item_ids == ("ITEM-HOTEL-01",)
        )
        return _selection(candidate)

    result = _run_immediate(
        run_source_backed_agent_loop(
            state,
            decide=decide,
            kernel=kernel,
            catalog=catalog,
            budget=SourceBackedAgentLoopBudget(max_decisions=1),
        )
    )

    assert result.loop_stop_reason == "decision_limit"
    assert result.usage.decision_rounds == 1
    assert result.usage.tool_executions == 1
    assert result.state.work_items[0].material_policy_result is None
    assert result.state.work_items[1].material_policy_result is not None
    first_context = contexts[0]
    lookup_targets = {
        item.target_work_item_ids
        for item in first_context.candidate_snapshot.candidates
        if item.action_type == "lookup_policy"
    }
    assert lookup_targets == {
        ("ITEM-RAIL-01",),
        ("ITEM-HOTEL-01",),
        ("ITEM-MEAL-01",),
        ("ITEM-TAXI-01",),
    }
    assert {
        item.candidate_id for item in result.trace_events[0].candidates
    } == {
        item.candidate_id
        for item in first_context.candidate_snapshot.candidates
    }


def test_loop_rejects_forged_candidates_until_rejection_limit() -> None:
    state = initialize_source_backed_agent_state(_application())
    catalog = _active_catalog_all_rules()
    kernel = SourceBackedAgentExecutionKernel(
        catalog=catalog,
        policy_lookup=_ready_policy_lookup,
    )

    def decide(context):
        return SourceBackedCandidateSelection(
            candidate_id="source-cand-000000000000000000000000",
            observed_state_version=context.state_version,
            reason_code="advance_unblocked_item",
        )

    result = _run_immediate(
        run_source_backed_agent_loop(
            state,
            decide=decide,
            kernel=kernel,
            catalog=catalog,
            budget=SourceBackedAgentLoopBudget(
                max_rejected_selections=2,
            ),
        )
    )

    assert result.loop_stop_reason == "rejection_limit"
    assert result.state == state
    assert result.usage.decision_rounds == 2
    assert result.usage.rejected_selections == 2
    assert result.usage.tool_executions == 0
    assert all(
        event.guard_outcome == "unknown_candidate"
        and event.action_applied is False
        and event.state_version_before == event.state_version_after
        for event in result.trace_events
    )


def test_loop_stops_before_executing_a_tool_beyond_budget() -> None:
    state = initialize_source_backed_agent_state(_application())
    catalog = _active_catalog_all_rules()
    kernel = SourceBackedAgentExecutionKernel(
        catalog=catalog,
        policy_lookup=_ready_policy_lookup,
    )
    calls = 0

    def decide(context):
        nonlocal calls
        calls += 1
        return _selection(context.candidate_snapshot.candidates[0])

    result = _run_immediate(
        run_source_backed_agent_loop(
            state,
            decide=decide,
            kernel=kernel,
            catalog=catalog,
            budget=SourceBackedAgentLoopBudget(max_tool_executions=1),
        )
    )

    assert result.loop_stop_reason == "tool_execution_limit"
    assert result.usage.decision_rounds == 1
    assert result.usage.tool_executions == 1
    assert result.state.state_version == state.state_version + 1
    assert calls == 1


def test_loop_runs_multiple_tools_until_real_user_input_is_required() -> None:
    state = initialize_source_backed_agent_state(
        _application(_with_materials(_payload()))
    )
    catalog = _active_catalog_all_rules()
    kernel = SourceBackedAgentExecutionKernel(
        catalog=catalog,
        policy_lookup=_ready_policy_lookup,
    )

    def decide(context):
        return _selection(context.candidate_snapshot.candidates[0])

    result = _run_immediate(
        run_source_backed_agent_loop(
            state,
            decide=decide,
            kernel=kernel,
            catalog=catalog,
        )
    )

    assert result.loop_stop_reason == "awaiting_user_input"
    assert result.state.status == "awaiting_user_input"
    assert result.state.pending_user_request is not None
    assert result.usage.decision_rounds > 4
    assert result.usage.tool_executions > 4
    assert result.usage.user_interactions == 1
    assert result.usage.rejected_selections == 0
    assert result.usage.policy_lookups
    assert result.trace_events[-1].tool_executed is False
    assert result.trace_events[-1].guard_outcome == "allowed"
