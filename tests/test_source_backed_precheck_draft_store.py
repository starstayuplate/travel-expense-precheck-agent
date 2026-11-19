from datetime import datetime, timezone

from pydantic import ValidationError
import pytest

from app.models.source_backed_material_check import (
    MaterialRuleEvaluation,
    SourceBackedMaterialCheckResult,
)
from app.models.source_backed_operation_status import (
    SourceBackedOperationStatusRequest,
)
from app.models.source_backed_precheck_draft import (
    AdjustmentConfirmation,
    SourceBackedDraftCreateRequest,
)
from app.models.source_backed_precheck_input import (
    ExpenseInputCategory,
    SourceBackedPrecheckApplication,
)
from app.models.source_backed_reimbursement_calculation import (
    SourceBackedCalculationResult,
)
from app.models.source_backed_rule_catalog import SourceBackedRuleCatalog
from app.services.source_backed_precheck_draft_store import (
    InMemorySourceBackedDraftStore,
    SourceBackedDraftOperationConflict,
    SourceBackedDraftPrerequisiteError,
    SourceBackedDraftResponseTimeout,
)
from app.services.source_backed_rule_catalog import (
    load_source_backed_rule_catalog,
)


FIXED_NOW = datetime(2026, 10, 23, 9, 30, tzinfo=timezone.utc)

TRANSPORT_RULE = "RULE-TRANSPORT-OTHER-FUNDS-OTHER"
LODGING_RULE = "RULE-LODGING-OTHER-FUNDS-OTHER-CITIES"
MEAL_DAILY_RULE = "RULE-MEAL-DAILY-ALLOWANCE"
MEAL_DEDUCTION_RULE = "RULE-MEAL-COVERED-REGULAR-MEAL-DEDUCTION"
NATURAL_DAYS_RULE = "RULE-NATURAL-DAYS-INCLUSIVE"
LOCAL_METHOD_RULE = "RULE-LOCAL-TRANSPORT-METHOD-EXCLUSIVE"
TRANSPORT_MATERIAL_RULE = "RULE-MATERIAL-TRANSPORT-TICKET"
LODGING_MATERIAL_RULE = "RULE-MATERIAL-LODGING-INVOICE"
LOCAL_MATERIAL_RULE = "RULE-MATERIAL-LOCAL-TRANSPORT-TICKET"

ALL_APPLIED_RULES = (
    TRANSPORT_RULE,
    LODGING_RULE,
    MEAL_DAILY_RULE,
    MEAL_DEDUCTION_RULE,
    NATURAL_DAYS_RULE,
    LOCAL_METHOD_RULE,
    TRANSPORT_MATERIAL_RULE,
    LODGING_MATERIAL_RULE,
    LOCAL_MATERIAL_RULE,
)


def _application() -> SourceBackedPrecheckApplication:
    return SourceBackedPrecheckApplication.model_validate(
        {
            "task_id": "PRECHECK-DRAFT-CASE",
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
            "materials": [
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
                },
                {
                    "material_id": "MAT-TAXI-001",
                    "work_item_id": "ITEM-TAXI-01",
                    "material_type": "local_transport_ticket",
                    "present": True,
                },
            ],
        }
    )


def _active_catalog(*rule_ids: str) -> SourceBackedRuleCatalog:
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
            if rule["rule_id"] in rule_ids:
                rule["review"]["current_applicability_status"] = "verified_active"
    return SourceBackedRuleCatalog.model_validate(raw)


def _material_result(
    *,
    application: SourceBackedPrecheckApplication,
    work_item_id: str,
    category: ExpenseInputCategory,
    check_digit: str,
    rule_id: str | None,
    material_ids: tuple[str, ...] = (),
) -> SourceBackedMaterialCheckResult:
    evaluations = ()
    evaluated_rule_ids = ()
    if rule_id is not None:
        rule = load_source_backed_rule_catalog().rule_by_id(rule_id)
        evaluations = (
            MaterialRuleEvaluation(
                rule_id=rule.rule_id,
                rule_version=rule.rule_version,
                category=category,
                trigger="always",
                triggered=True,
                status="satisfied",
                source_execution_allowed=True,
                evidence_ids=rule.evidence_ids,
                provided_material_ids=material_ids,
            ),
        )
        evaluated_rule_ids = (rule_id,)
    return SourceBackedMaterialCheckResult(
        check_id=f"source-material-check-{check_digit * 20}",
        task_id=application.task_id,
        work_item_id=work_item_id,
        category=category,
        structural_status="complete",
        decision_status="material_ready",
        materials_allow_draft_entry=True,
        policy_lookup_status="rules_ready",
        evaluated_rule_ids=evaluated_rule_ids,
        evaluations=evaluations,
        checked_material_ids=material_ids,
    )


def _calculation(
    *,
    application: SourceBackedPrecheckApplication,
    material: SourceBackedMaterialCheckResult,
    calculation_digit: str,
    rule_ids: tuple[str, ...],
    claimed: int,
    confirmable: int,
) -> SourceBackedCalculationResult:
    adjustment = claimed - confirmable
    return SourceBackedCalculationResult(
        calculation_id=f"source-calculation-{calculation_digit * 20}",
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
        required_rule_ids=rule_ids,
        executed_rule_ids=rule_ids,
        formula_code=f"test_{material.category}",
        formula_expression="source_governed_formula",
        policy_limit_or_entitlement_fen=confirmable,
        deduction_fen=adjustment,
        proposed_confirmable_amount_fen=confirmable,
        proposed_adjustment_fen=adjustment,
        requires_user_confirmation=bool(adjustment),
    )


def _request(
    *,
    operation_id: str = "operation-source-draft-01",
    state_version: int = 1,
) -> SourceBackedDraftCreateRequest:
    application = _application()
    transport_material = _material_result(
        application=application,
        work_item_id=application.transport.work_item_id,
        category="transport",
        check_digit="1",
        rule_id=TRANSPORT_MATERIAL_RULE,
        material_ids=("MAT-RAIL-001",),
    )
    lodging_material = _material_result(
        application=application,
        work_item_id=application.lodging.work_item_id,
        category="lodging",
        check_digit="2",
        rule_id=LODGING_MATERIAL_RULE,
        material_ids=("MAT-HOTEL-001",),
    )
    meal_material = _material_result(
        application=application,
        work_item_id=application.meals.work_item_id,
        category="meals",
        check_digit="3",
        rule_id=None,
    )
    local_material = _material_result(
        application=application,
        work_item_id=application.local_transport.work_item_id,
        category="local_transport",
        check_digit="4",
        rule_id=LOCAL_MATERIAL_RULE,
        material_ids=("MAT-TAXI-001",),
    )
    materials = (
        transport_material,
        lodging_material,
        meal_material,
        local_material,
    )
    calculations = (
        _calculation(
            application=application,
            material=transport_material,
            calculation_digit="a",
            rule_ids=(TRANSPORT_RULE,),
            claimed=46350,
            confirmable=46350,
        ),
        _calculation(
            application=application,
            material=lodging_material,
            calculation_digit="b",
            rule_ids=(LODGING_RULE,),
            claimed=118000,
            confirmable=80000,
        ),
        _calculation(
            application=application,
            material=meal_material,
            calculation_digit="c",
            rule_ids=(MEAL_DAILY_RULE, NATURAL_DAYS_RULE, MEAL_DEDUCTION_RULE),
            claimed=30000,
            confirmable=26000,
        ),
        _calculation(
            application=application,
            material=local_material,
            calculation_digit="d",
            rule_ids=(LOCAL_METHOD_RULE,),
            claimed=8600,
            confirmable=8600,
        ),
    )
    return SourceBackedDraftCreateRequest(
        task_id=application.task_id,
        operation_id=operation_id,
        state_version=state_version,
        application=application,
        material_results=materials,
        calculation_results=calculations,
        adjustment_confirmations=(
            AdjustmentConfirmation(
                work_item_id=application.lodging.work_item_id,
                calculation_id=calculations[1].calculation_id,
                proposed_adjustment_fen=38000,
            ),
            AdjustmentConfirmation(
                work_item_id=application.meals.work_item_id,
                calculation_id=calculations[2].calculation_id,
                proposed_adjustment_fen=4000,
            ),
        ),
    )


def test_creates_four_line_local_draft_with_source_trace() -> None:
    store = InMemorySourceBackedDraftStore(clock=lambda: FIXED_NOW)

    draft = store.create_draft(
        _request(),
        catalog=_active_catalog(*ALL_APPLIED_RULES),
    )

    assert draft.status == "local_precheck_draft_created"
    assert len(draft.lines) == 4
    assert draft.total_claimed_amount_fen == 202950
    assert draft.total_confirmable_amount_fen == 160950
    assert draft.total_adjustment_amount_fen == 42000
    assert set(draft.confirmed_adjustment_calculation_ids) == {
        "source-calculation-bbbbbbbbbbbbbbbbbbbb",
        "source-calculation-cccccccccccccccccccc",
    }
    assert {item.rule_id for item in draft.rule_trace} == set(ALL_APPLIED_RULES)
    assert all(item.evidence_ids and item.source_ids for item in draft.rule_trace)
    assert draft.formal_submission_performed is False
    assert draft.payment_performed is False
    assert draft.created_at == FIXED_NOW


def test_every_proposed_adjustment_requires_exact_user_confirmation() -> None:
    request = _request()
    payload = request.model_dump()
    payload["adjustment_confirmations"] = payload["adjustment_confirmations"][:1]

    with pytest.raises(ValidationError, match="所有且仅有拟核减"):
        SourceBackedDraftCreateRequest.model_validate(payload)

    wrong_amount = request.model_dump()
    wrong_amount["adjustment_confirmations"][0]["proposed_adjustment_fen"] = 1
    with pytest.raises(ValidationError, match="核减金额与计算结果不一致"):
        SourceBackedDraftCreateRequest.model_validate(wrong_amount)


def test_calculation_must_bind_same_material_check() -> None:
    payload = _request().model_dump()
    payload["calculation_results"][0]["material_check_id"] = (
        "source-material-check-99999999999999999999"
    )

    with pytest.raises(ValidationError, match="当前工作项的材料检查"):
        SourceBackedDraftCreateRequest.model_validate(payload)


def test_same_operation_is_idempotent_and_changed_payload_conflicts() -> None:
    store = InMemorySourceBackedDraftStore(clock=lambda: FIXED_NOW)
    catalog = _active_catalog(*ALL_APPLIED_RULES)
    request = _request()

    first = store.create_draft(request, catalog=catalog)
    second = store.create_draft(request, catalog=catalog)

    assert second == first
    assert store.draft_count == 1

    with pytest.raises(SourceBackedDraftOperationConflict, match="不同草稿内容"):
        store.create_draft(
            _request(state_version=2),
            catalog=catalog,
        )
    assert store.draft_count == 1


def test_timeout_commits_once_so_later_status_tool_can_recover() -> None:
    store = InMemorySourceBackedDraftStore(clock=lambda: FIXED_NOW)
    catalog = _active_catalog(*ALL_APPLIED_RULES)
    request = _request(operation_id="operation-source-timeout-01")

    with pytest.raises(SourceBackedDraftResponseTimeout):
        store.create_draft(
            request,
            catalog=catalog,
            simulate_response_timeout=True,
        )

    assert store.draft_count == 1
    recovered = store.create_draft(request, catalog=catalog)
    assert recovered.operation_id == request.operation_id
    assert store.draft_count == 1


def test_real_unknown_validity_catalog_refuses_draft_creation() -> None:
    store = InMemorySourceBackedDraftStore(clock=lambda: FIXED_NOW)

    with pytest.raises(
        SourceBackedDraftPrerequisiteError,
        match="有效性未确认",
    ):
        store.create_draft(
            _request(),
            catalog=load_source_backed_rule_catalog(),
        )

    assert store.draft_count == 0


def test_store_has_no_formal_submission_or_payment_capability() -> None:
    store = InMemorySourceBackedDraftStore()

    assert not hasattr(store, "submit")
    assert not hasattr(store, "pay")


def test_unknown_operation_is_read_only_and_safe_to_retry() -> None:
    store = InMemorySourceBackedDraftStore(clock=lambda: FIXED_NOW)

    result = store.get_operation_status(
        SourceBackedOperationStatusRequest(
            operation_id="operation-never-created-01"
        )
    )

    assert result.status == "unknown"
    assert result.safe_to_retry_same_operation_id is True
    assert result.next_action == "retry_same_operation_id"
    assert result.receipt is None
    assert store.draft_count == 0


def test_registered_and_in_progress_operations_have_distinct_actions() -> None:
    store = InMemorySourceBackedDraftStore(clock=lambda: FIXED_NOW)
    request = _request(operation_id="operation-status-stages-01")

    prepared = store.prepare_operation(request)
    assert prepared.status == "not_started"
    assert prepared.safe_to_retry_same_operation_id is True
    assert prepared.next_action == "retry_same_operation_id"

    running = store.mark_operation_in_progress(request.operation_id)
    assert running.status == "in_progress"
    assert running.safe_to_retry_same_operation_id is False
    assert running.next_action == "wait_and_recheck"
    assert running.receipt is None


def test_timeout_recovery_uses_completed_receipt_instead_of_duplicate_write() -> None:
    store = InMemorySourceBackedDraftStore(clock=lambda: FIXED_NOW)
    request = _request(operation_id="operation-status-timeout-01")
    catalog = _active_catalog(*ALL_APPLIED_RULES)

    with pytest.raises(SourceBackedDraftResponseTimeout):
        store.create_draft(
            request,
            catalog=catalog,
            simulate_response_timeout=True,
        )

    status = store.get_operation_status(
        SourceBackedOperationStatusRequest(
            operation_id=request.operation_id
        )
    )

    assert status.status == "completed"
    assert status.safe_to_retry_same_operation_id is False
    assert status.next_action == "use_existing_draft"
    assert status.receipt is not None
    assert status.receipt.total_confirmable_amount_fen == 160950
    assert status.receipt.formal_submission_performed is False
    assert status.receipt.payment_performed is False
    assert store.draft_count == 1


def test_prerequisite_failure_is_visible_and_can_be_retried_after_fix() -> None:
    store = InMemorySourceBackedDraftStore(clock=lambda: FIXED_NOW)
    request = _request(operation_id="operation-status-failed-01")

    with pytest.raises(SourceBackedDraftPrerequisiteError):
        store.create_draft(
            request,
            catalog=load_source_backed_rule_catalog(),
        )

    failed = store.get_operation_status(
        SourceBackedOperationStatusRequest(
            operation_id=request.operation_id
        )
    )
    assert failed.status == "failed"
    assert failed.failure_code == "prerequisite_error"
    assert failed.next_action == "fix_prerequisite_then_retry"
    assert failed.safe_to_retry_same_operation_id is True
    assert failed.receipt is None

    draft = store.create_draft(
        request,
        catalog=_active_catalog(*ALL_APPLIED_RULES),
    )
    recovered = store.get_operation_status(
        SourceBackedOperationStatusRequest(
            operation_id=request.operation_id
        )
    )
    assert recovered.status == "completed"
    assert recovered.receipt is not None
    assert recovered.receipt.draft_id == draft.draft_id


def test_status_query_never_changes_operation_state() -> None:
    store = InMemorySourceBackedDraftStore(clock=lambda: FIXED_NOW)
    request = _request(operation_id="operation-status-read-only-01")
    initial = store.prepare_operation(request)

    first = store.get_operation_status(
        SourceBackedOperationStatusRequest(operation_id=request.operation_id)
    )
    second = store.get_operation_status(
        SourceBackedOperationStatusRequest(operation_id=request.operation_id)
    )

    assert first.status == initial.status == "not_started"
    assert second.status == "not_started"
    assert first.payload_hash == second.payload_hash
    assert store.draft_count == 0
