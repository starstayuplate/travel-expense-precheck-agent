from copy import deepcopy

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
    SourceBackedCalculationRequest,
)
from app.models.source_backed_rule_catalog import SourceBackedRuleCatalog
from app.services.source_backed_reimbursement_calculator import (
    calculate_source_backed_reimbursement,
)
from app.services.source_backed_rule_catalog import (
    load_source_backed_rule_catalog,
)


LODGING_RULE = "RULE-LODGING-OTHER-FUNDS-OTHER-CITIES"
TRANSPORT_RULE = "RULE-TRANSPORT-OTHER-FUNDS-OTHER"
MEAL_DAILY_RULE = "RULE-MEAL-DAILY-ALLOWANCE"
MEAL_DEDUCTION_RULE = "RULE-MEAL-COVERED-REGULAR-MEAL-DEDUCTION"
NATURAL_DAYS_RULE = "RULE-NATURAL-DAYS-INCLUSIVE"
BREAKFAST_RULE = "RULE-LODGING-BREAKFAST-NO-MEAL-DEDUCTION"
LOCAL_DAILY_RULE = "RULE-LOCAL-TRANSPORT-DAILY-ALLOWANCE"
LOCAL_DEDUCTION_RULE = "RULE-LOCAL-TRANSPORT-COVERED-HALF-DAY-DEDUCTION"
LOCAL_METHOD_RULE = "RULE-LOCAL-TRANSPORT-METHOD-EXCLUSIVE"


def _payload() -> dict:
    return {
        "task_id": "PRECHECK-CALC-CASE",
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


def _application(payload: dict | None = None) -> SourceBackedPrecheckApplication:
    return SourceBackedPrecheckApplication.model_validate(payload or _payload())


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


def _policy(
    application: SourceBackedPrecheckApplication,
    *rule_ids: str,
    executable: bool,
) -> SourceBackedPolicyLookupResult:
    return SourceBackedPolicyLookupResult(
        task_id=application.task_id,
        status="rules_ready" if executable else "human_review_required",
        retrieval_status="evidence_retrieved",
        question="本工作项如何计算？",
        matched_rule_ids=rule_ids,
        executable_rule_ids=rule_ids if executable else (),
        review_required_rule_ids=() if executable else rule_ids,
        reason_codes=() if executable else ("source_validity_unknown",),
    )


def _material_result(
    application: SourceBackedPrecheckApplication,
    *,
    category: ExpenseInputCategory,
    ready: bool,
) -> SourceBackedMaterialCheckResult:
    work_item_id = {
        "transport": application.transport.work_item_id,
        "lodging": application.lodging.work_item_id,
        "meals": application.meals.work_item_id,
        "local_transport": application.local_transport.work_item_id,
    }[category]
    if ready:
        return SourceBackedMaterialCheckResult(
            check_id="source-material-check-00000000000000000000",
            task_id=application.task_id,
            work_item_id=work_item_id,
            category=category,
            structural_status="complete",
            decision_status="material_ready",
            materials_allow_draft_entry=True,
            policy_lookup_status="rules_ready",
        )
    return SourceBackedMaterialCheckResult(
        check_id="source-material-check-00000000000000000000",
        task_id=application.task_id,
        work_item_id=work_item_id,
        category=category,
        structural_status="complete",
        decision_status="human_review_required",
        materials_allow_draft_entry=False,
        policy_lookup_status="human_review_required",
        issues=(
            MaterialCheckIssue(
                code="rule_not_currently_executable",
                severity="human_review",
            ),
        ),
    )


def _calculate(
    application: SourceBackedPrecheckApplication,
    *,
    category: ExpenseInputCategory,
    rule_ids: tuple[str, ...],
    catalog: SourceBackedRuleCatalog,
    executable: bool = True,
    materials_ready: bool = True,
):
    work_item_id = {
        "transport": application.transport.work_item_id,
        "lodging": application.lodging.work_item_id,
        "meals": application.meals.work_item_id,
        "local_transport": application.local_transport.work_item_id,
    }[category]
    return calculate_source_backed_reimbursement(
        SourceBackedCalculationRequest(
            task_id=application.task_id,
            work_item_id=work_item_id,
            application=application,
            policy_lookup_result=_policy(
                application,
                *rule_ids,
                executable=executable,
            ),
            material_check_result=_material_result(
                application,
                category=category,
                ready=materials_ready,
            ),
        ),
        catalog=catalog,
    )


def test_real_catalog_blocks_unknown_rules_without_leaking_calculated_amount() -> None:
    application = _application()

    result = _calculate(
        application,
        category="lodging",
        rule_ids=(LODGING_RULE,),
        catalog=load_source_backed_rule_catalog(),
        executable=False,
        materials_ready=False,
    )

    assert result.status == "blocked"
    assert {item.code for item in result.blockers} == {
        "materials_not_ready",
        "required_rule_not_executable",
    }
    assert result.claimed_amount_fen == 118000
    assert result.formula_expression is None
    assert result.policy_limit_or_entitlement_fen is None
    assert result.proposed_confirmable_amount_fen is None
    assert result.proposed_adjustment_fen is None


def test_lodging_uses_dynamic_person_night_limit_and_proposes_reduction() -> None:
    application = _application()

    result = _calculate(
        application,
        category="lodging",
        rule_ids=(LODGING_RULE,),
        catalog=_active_catalog(LODGING_RULE),
    )

    assert result.status == "calculated_adjustment_proposed"
    assert result.policy_limit_or_entitlement_fen == 40000 * 2 * 1
    assert result.proposed_confirmable_amount_fen == 80000
    assert result.proposed_adjustment_fen == 38000
    assert result.requires_user_confirmation is True


def test_lodging_two_people_one_night_reduces_total_above_person_day_limit() -> None:
    payload = _payload()
    payload["lodging"].update(
        {
            "check_in": "2026-11-10",
            "check_out": "2026-11-11",
            "nights": 1,
            "occupant_count": 2,
            "claimed_amount_fen": 100000,
        }
    )
    application = _application(payload)

    result = _calculate(
        application,
        category="lodging",
        rule_ids=(LODGING_RULE,),
        catalog=_active_catalog(LODGING_RULE),
    )

    assert result.status == "calculated_adjustment_proposed"
    assert result.policy_limit_or_entitlement_fen == 40000 * 1 * 2
    assert result.proposed_confirmable_amount_fen == 80000
    assert result.proposed_adjustment_fen == 20000


def test_meal_calculation_deducts_only_provided_regular_meals() -> None:
    application = _application()
    rule_ids = (MEAL_DAILY_RULE, NATURAL_DAYS_RULE, MEAL_DEDUCTION_RULE)

    result = _calculate(
        application,
        category="meals",
        rule_ids=rule_ids,
        catalog=_active_catalog(*rule_ids),
    )

    assert result.policy_limit_or_entitlement_fen == 26000
    assert result.deduction_fen == 4000
    assert result.proposed_confirmable_amount_fen == 26000
    assert result.proposed_adjustment_fen == 4000


def test_meal_calculation_uses_people_days_and_covered_meal_person_count() -> None:
    payload = _payload()
    payload["meals"].update(
        {
            "traveler_count": 2,
            "covered_regular_meal_person_count": 2,
            "claimed_amount_fen": 60900,
            "provided_meals": [],
        }
    )
    application = _application(payload)
    rule_ids = (MEAL_DAILY_RULE, NATURAL_DAYS_RULE, MEAL_DEDUCTION_RULE)

    result = _calculate(
        application,
        category="meals",
        rule_ids=rule_ids,
        catalog=_active_catalog(*rule_ids),
    )

    assert result.policy_limit_or_entitlement_fen == 52000
    assert result.deduction_fen == 8000
    assert result.proposed_confirmable_amount_fen == 52000
    assert result.proposed_adjustment_fen == 8900


def test_lodging_breakfast_is_not_deducted() -> None:
    payload = _payload()
    payload["meals"]["provided_meals"] = [
        {
            "meal_date": "2026-11-11",
            "meal_type": "breakfast",
            "provider": "lodging",
        }
    ]
    application = _application(payload)
    rule_ids = (
        MEAL_DAILY_RULE,
        NATURAL_DAYS_RULE,
        MEAL_DEDUCTION_RULE,
        BREAKFAST_RULE,
    )

    result = _calculate(
        application,
        category="meals",
        rule_ids=rule_ids,
        catalog=_active_catalog(*rule_ids),
    )

    assert result.status == "calculated_no_adjustment"
    assert result.deduction_fen == 0
    assert result.proposed_confirmable_amount_fen == 30000


def test_local_daily_allowance_uses_structured_covered_half_days() -> None:
    payload = _payload()
    payload["local_transport"] = {
        "work_item_id": "ITEM-TAXI-01",
        "reimbursement_method": "daily_allowance",
        "claimed_amount_fen": 24000,
        "covered_by_other_party_half_days": 2,
        "receipts": [],
    }
    application = _application(payload)
    rule_ids = (
        LOCAL_METHOD_RULE,
        LOCAL_DAILY_RULE,
        NATURAL_DAYS_RULE,
        LOCAL_DEDUCTION_RULE,
    )

    result = _calculate(
        application,
        category="local_transport",
        rule_ids=rule_ids,
        catalog=_active_catalog(*rule_ids),
    )

    assert result.policy_limit_or_entitlement_fen == 16000
    assert result.deduction_fen == 8000
    assert result.proposed_adjustment_fen == 8000


def test_missing_train_type_blocks_instead_of_guessing_from_service_class() -> None:
    payload = _payload()
    del payload["transport"]["segments"][0]["train_service_type"]
    application = _application(payload)

    result = _calculate(
        application,
        category="transport",
        rule_ids=(TRANSPORT_RULE,),
        catalog=_active_catalog(TRANSPORT_RULE),
    )

    assert result.status == "blocked"
    assert {item.code for item in result.blockers} == {
        "train_service_type_missing"
    }
    assert result.proposed_confirmable_amount_fen is None


def test_allowed_train_class_is_reimbursed_at_actual_claim() -> None:
    application = _application()

    result = _calculate(
        application,
        category="transport",
        rule_ids=(TRANSPORT_RULE,),
        catalog=_active_catalog(TRANSPORT_RULE),
    )

    assert result.status == "calculated_no_adjustment"
    assert result.proposed_confirmable_amount_fen == 46350
    assert result.executed_rule_ids == (TRANSPORT_RULE,)


def test_missing_policy_rule_blocks_even_when_catalog_rule_is_active() -> None:
    application = _application()

    result = _calculate(
        application,
        category="meals",
        rule_ids=(MEAL_DAILY_RULE, NATURAL_DAYS_RULE),
        catalog=_active_catalog(
            MEAL_DAILY_RULE,
            NATURAL_DAYS_RULE,
            MEAL_DEDUCTION_RULE,
        ),
    )

    assert result.status == "blocked"
    assert any(
        item.code == "required_rule_not_retrieved"
        and item.rule_id == MEAL_DEDUCTION_RULE
        for item in result.blockers
    )


def test_reception_work_meal_exception_is_not_self_approved() -> None:
    payload = deepcopy(_payload())
    payload["meals"]["provided_meals"][0][
        "reception_work_meal_exception_claimed"
    ] = True
    application = _application(payload)
    rule_ids = (MEAL_DAILY_RULE, NATURAL_DAYS_RULE, MEAL_DEDUCTION_RULE)

    result = _calculate(
        application,
        category="meals",
        rule_ids=rule_ids,
        catalog=_active_catalog(*rule_ids),
    )

    assert result.status == "blocked"
    assert {item.code for item in result.blockers} == {
        "meal_exception_needs_review"
    }
