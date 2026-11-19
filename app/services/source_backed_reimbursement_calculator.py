"""Deterministic, source-governed reimbursement calculations for PRECHECK."""

from __future__ import annotations

from hashlib import sha256
import json

from app.models.source_backed_precheck_input import ExpenseInputCategory
from app.models.source_backed_reimbursement_calculation import (
    CalculationBlocker,
    CalculationOperand,
    SourceBackedCalculationRequest,
    SourceBackedCalculationResult,
)
from app.models.source_backed_rule_catalog import (
    AllowanceTableRule,
    BehaviorRule,
    LodgingLimitRule,
    SourceBackedRuleCatalog,
    TransportActualExpenseRule,
    TransportClassRule,
)


_MEAL_DAILY_RULE = "RULE-MEAL-DAILY-ALLOWANCE"
_MEAL_DEDUCTION_RULE = "RULE-MEAL-COVERED-REGULAR-MEAL-DEDUCTION"
_NATURAL_DAYS_RULE = "RULE-NATURAL-DAYS-INCLUSIVE"
_LODGING_BREAKFAST_RULE = "RULE-LODGING-BREAKFAST-NO-MEAL-DEDUCTION"
_LOCAL_DAILY_RULE = "RULE-LOCAL-TRANSPORT-DAILY-ALLOWANCE"
_LOCAL_DEDUCTION_RULE = "RULE-LOCAL-TRANSPORT-COVERED-HALF-DAY-DEDUCTION"
_LOCAL_METHOD_RULE = "RULE-LOCAL-TRANSPORT-METHOD-EXCLUSIVE"


def calculate_source_backed_reimbursement(
    request: SourceBackedCalculationRequest,
    *,
    catalog: SourceBackedRuleCatalog,
) -> SourceBackedCalculationResult:
    """Calculate one work item; never execute unverified or unretrieved rules."""

    category = request.material_check_result.category
    claimed_amount_fen = _claimed_amount(request, category)
    required_rule_ids, fact_blockers = _plan_required_rules(
        request=request,
        catalog=catalog,
        category=category,
    )
    blockers = list(fact_blockers)

    if not request.material_check_result.allows_provisional_calculation:
        blockers.append(CalculationBlocker(code="materials_not_ready"))
    blockers.extend(
        _policy_blockers(
            request=request,
            catalog=catalog,
            required_rule_ids=required_rule_ids,
        )
    )
    blockers = list(dict.fromkeys(blockers))
    if blockers:
        return _result(
            task_id=request.task_id,
            work_item_id=request.work_item_id,
            category=category,
            material_check_id=request.material_check_result.check_id,
            status="blocked",
            claimed_amount_fen=claimed_amount_fen,
            required_rule_ids=required_rule_ids,
            blockers=tuple(blockers),
        )

    if category == "transport":
        return _calculate_transport(request, required_rule_ids)
    if category == "lodging":
        return _calculate_lodging(request, catalog, required_rule_ids)
    if category == "meals":
        return _calculate_meals(request, catalog, required_rule_ids)
    if category == "local_transport":
        return _calculate_local_transport(request, catalog, required_rule_ids)
    raise ValueError(f"未支持的计算类别：{category}")


def _plan_required_rules(
    *,
    request: SourceBackedCalculationRequest,
    catalog: SourceBackedRuleCatalog,
    category: ExpenseInputCategory,
) -> tuple[tuple[str, ...], tuple[CalculationBlocker, ...]]:
    application = request.application
    required: list[str] = []
    blockers: list[CalculationBlocker] = []

    if category == "transport":
        class_rule = _transport_class_rule(request, catalog)
        for segment in application.transport.segments:
            if segment.transport_mode in {"train", "air", "ship"}:
                required.append(class_rule.rule_id)
                if segment.transport_mode == "train" and segment.train_service_type is None:
                    blockers.append(
                        CalculationBlocker(
                            code="train_service_type_missing",
                            segment_id=segment.segment_id,
                        )
                    )
                else:
                    class_group = (
                        segment.train_service_type
                        if segment.transport_mode == "train"
                        else segment.transport_mode
                    )
                    allowed = getattr(class_rule.allowed_classes, class_group)
                    if segment.service_class not in allowed:
                        blockers.append(
                            CalculationBlocker(
                                code="transport_class_not_allowed",
                                rule_id=class_rule.rule_id,
                                segment_id=segment.segment_id,
                            )
                        )
            else:
                actual_rule = _transport_actual_rule(catalog, segment)
                required.append(actual_rule.rule_id)
            if segment.paid_by_other_party:
                blockers.append(
                    CalculationBlocker(
                        code="transport_paid_by_other_party",
                        segment_id=segment.segment_id,
                    )
                )
            if segment.had_refund_or_change:
                blockers.append(
                    CalculationBlocker(
                        code="transport_refund_or_change_needs_review",
                        segment_id=segment.segment_id,
                    )
                )
            if segment.exceeds_declared_standard:
                blockers.append(
                    CalculationBlocker(
                        code="declared_standard_exception_needs_review",
                        segment_id=segment.segment_id,
                    )
                )

    elif category == "lodging":
        lodging_rule = _lodging_rule(request, catalog)
        required.append(lodging_rule.rule_id)
        if application.lodging.designated_hotel_exception_claimed:
            blockers.append(
                CalculationBlocker(code="lodging_exception_needs_review")
            )

    elif category == "meals":
        required.extend((_MEAL_DAILY_RULE, _NATURAL_DAYS_RULE))
        meals = application.meals.provided_meals
        if meals or application.meals.covered_regular_meal_person_count:
            required.append(_MEAL_DEDUCTION_RULE)
        if any(
            meal.meal_type == "breakfast" and meal.provider == "lodging"
            for meal in meals
        ):
            required.append(_LODGING_BREAKFAST_RULE)
        if any(meal.reception_work_meal_exception_claimed for meal in meals):
            blockers.append(
                CalculationBlocker(code="meal_exception_needs_review")
            )

    elif category == "local_transport":
        local = application.local_transport
        if _work_item_has_vehicle_rental(
            application,
            application.local_transport.work_item_id,
        ):
            required.append("RULE-TRANSPORT-RENTAL-ACTUAL")
        if local.reimbursement_method == "undecided":
            blockers.append(
                CalculationBlocker(code="local_transport_method_undecided")
            )
        else:
            required.append(_LOCAL_METHOD_RULE)
        if local.reimbursement_method == "daily_allowance":
            required.extend((_LOCAL_DAILY_RULE, _NATURAL_DAYS_RULE))
            if local.covered_by_other_party_half_days is None:
                blockers.append(
                    CalculationBlocker(code="covered_half_days_missing")
                )
            elif local.covered_by_other_party_half_days:
                required.append(_LOCAL_DEDUCTION_RULE)

    return tuple(dict.fromkeys(required)), tuple(blockers)


def _policy_blockers(
    *,
    request: SourceBackedCalculationRequest,
    catalog: SourceBackedRuleCatalog,
    required_rule_ids: tuple[str, ...],
) -> tuple[CalculationBlocker, ...]:
    policy = request.policy_lookup_result
    if policy.retrieval_status != "evidence_retrieved":
        return (CalculationBlocker(code="policy_evidence_unavailable"),)

    blockers: list[CalculationBlocker] = []
    for rule_id in required_rule_ids:
        if rule_id not in policy.matched_rule_ids:
            blockers.append(
                CalculationBlocker(
                    code="required_rule_not_retrieved",
                    rule_id=rule_id,
                )
            )
            continue
        if (
            rule_id not in policy.executable_rule_ids
            or not catalog.automatic_execution_allowed(rule_id)
        ):
            blockers.append(
                CalculationBlocker(
                    code="required_rule_not_executable",
                    rule_id=rule_id,
                )
            )
    return tuple(blockers)


def _calculate_transport(
    request: SourceBackedCalculationRequest,
    required_rule_ids: tuple[str, ...],
) -> SourceBackedCalculationResult:
    segments = request.application.transport.segments
    claimed = sum(item.claimed_amount_fen for item in segments)
    operands: list[CalculationOperand] = []
    for segment in segments:
        operands.append(
            CalculationOperand(
                name=f"{segment.segment_id}_claimed_amount",
                value=segment.claimed_amount_fen,
                unit="fen",
                source="user_input",
            )
        )
        operands.append(
            CalculationOperand(
                name=f"{segment.segment_id}_service_class",
                value=segment.service_class,
                unit="class_code",
                source="user_input",
            )
        )
    return _successful_result(
        request=request,
        category="transport",
        claimed_amount_fen=claimed,
        required_rule_ids=required_rule_ids,
        formula_code="eligible_transport_actual_expense",
        formula_expression="sum(eligible_segment_claimed_amount_fen)",
        operands=tuple(operands),
        policy_limit_or_entitlement_fen=None,
        deduction_fen=0,
        proposed_confirmable_amount_fen=claimed,
    )


def _calculate_lodging(
    request: SourceBackedCalculationRequest,
    catalog: SourceBackedRuleCatalog,
    required_rule_ids: tuple[str, ...],
) -> SourceBackedCalculationResult:
    lodging = request.application.lodging
    rule = _lodging_rule(request, catalog)
    rate = rule.rates_fen_per_person_day.amount_for(
        request.application.traveler.traveler_category
    )
    limit = rate * lodging.nights * lodging.occupant_count
    proposed = min(lodging.claimed_amount_fen, limit)
    return _successful_result(
        request=request,
        category="lodging",
        claimed_amount_fen=lodging.claimed_amount_fen,
        required_rule_ids=required_rule_ids,
        formula_code="lodging_limit_by_person_night",
        formula_expression=(
            "min(claimed_amount_fen, "
            "rate_fen_per_person_day * nights * occupant_count)"
        ),
        operands=(
            CalculationOperand(
                name="claimed_amount",
                value=lodging.claimed_amount_fen,
                unit="fen",
                source="user_input",
            ),
            CalculationOperand(
                name="rate",
                value=rate,
                unit="fen_per_person_day",
                source="structured_rule",
                rule_id=rule.rule_id,
            ),
            CalculationOperand(
                name="nights",
                value=lodging.nights,
                unit="night",
                source="user_input",
            ),
            CalculationOperand(
                name="occupant_count",
                value=lodging.occupant_count,
                unit="person",
                source="user_input",
            ),
        ),
        policy_limit_or_entitlement_fen=limit,
        deduction_fen=0,
        proposed_confirmable_amount_fen=proposed,
    )


def _calculate_meals(
    request: SourceBackedCalculationRequest,
    catalog: SourceBackedRuleCatalog,
    required_rule_ids: tuple[str, ...],
) -> SourceBackedCalculationResult:
    meals = request.application.meals
    daily_rule = _allowance_rule(catalog, _MEAL_DAILY_RULE)
    daily_rate = (
        daily_rule.special_amount_fen
        if request.application.trip.destination_province
        in daily_rule.special_destination_provinces
        else daily_rule.amount_fen
    )
    assert daily_rate is not None
    regular_meal_count = (
        meals.covered_regular_meal_person_count
        or sum(
            item.meal_type in {"lunch", "dinner"}
            for item in meals.provided_meals
        )
    )
    deduction_rate = 0
    if regular_meal_count:
        deduction_rule = _allowance_rule(catalog, _MEAL_DEDUCTION_RULE)
        assert deduction_rule.amount_fen is not None
        deduction_rate = deduction_rule.amount_fen
    deduction = deduction_rate * regular_meal_count
    entitlement = max(
        daily_rate * meals.natural_days * meals.traveler_count - deduction,
        0,
    )
    proposed = min(meals.claimed_amount_fen, entitlement)

    operands = [
        CalculationOperand(
            name="claimed_amount",
            value=meals.claimed_amount_fen,
            unit="fen",
            source="user_input",
        ),
        CalculationOperand(
            name="daily_rate",
            value=daily_rate,
            unit="fen_per_person_day",
            source="structured_rule",
            rule_id=daily_rule.rule_id,
        ),
        CalculationOperand(
            name="natural_days",
            value=meals.natural_days,
            unit="day",
            source="user_input",
        ),
        CalculationOperand(
            name="traveler_count",
            value=meals.traveler_count,
            unit="person",
            source="user_input",
        ),
    ]
    if regular_meal_count:
        operands.extend(
            (
                CalculationOperand(
                    name="covered_regular_meal_deduction",
                    value=deduction_rate,
                    unit="fen_per_regular_meal",
                    source="structured_rule",
                    rule_id=_MEAL_DEDUCTION_RULE,
                ),
                CalculationOperand(
                    name="covered_regular_meal_count",
                    value=regular_meal_count,
                    unit="meal",
                    source="user_input",
                ),
            )
        )
    return _successful_result(
        request=request,
        category="meals",
        claimed_amount_fen=meals.claimed_amount_fen,
        required_rule_ids=required_rule_ids,
        formula_code="meal_daily_allowance_less_covered_meals",
        formula_expression=(
            "min(claimed_amount_fen, max(daily_rate * natural_days * traveler_count - "
            "covered_regular_meal_deduction * covered_regular_meal_count, 0))"
        ),
        operands=tuple(operands),
        policy_limit_or_entitlement_fen=entitlement,
        deduction_fen=deduction,
        proposed_confirmable_amount_fen=proposed,
    )


def _calculate_local_transport(
    request: SourceBackedCalculationRequest,
    catalog: SourceBackedRuleCatalog,
    required_rule_ids: tuple[str, ...],
) -> SourceBackedCalculationResult:
    local = request.application.local_transport
    if local.reimbursement_method == "actual_expense":
        return _successful_result(
            request=request,
            category="local_transport",
            claimed_amount_fen=local.claimed_amount_fen,
            required_rule_ids=required_rule_ids,
            formula_code="local_transport_actual_expense",
            formula_expression="sum(receipt_amount_fen)",
            operands=tuple(
                CalculationOperand(
                    name=f"{receipt.receipt_id}_amount",
                    value=receipt.amount_fen,
                    unit="fen",
                    source="user_input",
                )
                for receipt in local.receipts
            ),
            policy_limit_or_entitlement_fen=None,
            deduction_fen=0,
            proposed_confirmable_amount_fen=local.claimed_amount_fen,
        )

    daily_rule = _allowance_rule(catalog, _LOCAL_DAILY_RULE)
    assert daily_rule.amount_fen is not None
    half_days = local.covered_by_other_party_half_days
    assert half_days is not None
    deduction_rate = 0
    if half_days:
        deduction_rule = _allowance_rule(catalog, _LOCAL_DEDUCTION_RULE)
        assert deduction_rule.amount_fen is not None
        deduction_rate = deduction_rule.amount_fen
    deduction = deduction_rate * half_days
    entitlement = max(
        daily_rule.amount_fen * request.application.trip.natural_days - deduction,
        0,
    )
    proposed = min(local.claimed_amount_fen, entitlement)
    operands = [
        CalculationOperand(
            name="claimed_amount",
            value=local.claimed_amount_fen,
            unit="fen",
            source="user_input",
        ),
        CalculationOperand(
            name="daily_rate",
            value=daily_rule.amount_fen,
            unit="fen_per_person_day",
            source="structured_rule",
            rule_id=daily_rule.rule_id,
        ),
        CalculationOperand(
            name="natural_days",
            value=request.application.trip.natural_days,
            unit="day",
            source="user_input",
        ),
    ]
    if half_days:
        operands.extend(
            (
                CalculationOperand(
                    name="covered_half_day_deduction",
                    value=deduction_rate,
                    unit="fen_per_half_day",
                    source="structured_rule",
                    rule_id=_LOCAL_DEDUCTION_RULE,
                ),
                CalculationOperand(
                    name="covered_half_days",
                    value=half_days,
                    unit="half_day",
                    source="user_input",
                ),
            )
        )
    return _successful_result(
        request=request,
        category="local_transport",
        claimed_amount_fen=local.claimed_amount_fen,
        required_rule_ids=required_rule_ids,
        formula_code="local_transport_daily_allowance_less_covered_half_days",
        formula_expression=(
            "min(claimed_amount_fen, max(daily_rate * natural_days - "
            "covered_half_day_deduction * covered_half_days, 0))"
        ),
        operands=tuple(operands),
        policy_limit_or_entitlement_fen=entitlement,
        deduction_fen=deduction,
        proposed_confirmable_amount_fen=proposed,
    )


def _successful_result(
    *,
    request: SourceBackedCalculationRequest,
    category: ExpenseInputCategory,
    claimed_amount_fen: int,
    required_rule_ids: tuple[str, ...],
    formula_code: str,
    formula_expression: str,
    operands: tuple[CalculationOperand, ...],
    policy_limit_or_entitlement_fen: int | None,
    deduction_fen: int,
    proposed_confirmable_amount_fen: int,
) -> SourceBackedCalculationResult:
    adjustment = claimed_amount_fen - proposed_confirmable_amount_fen
    status = (
        "calculated_adjustment_proposed"
        if adjustment
        else "calculated_no_adjustment"
    )
    return _result(
        task_id=request.task_id,
        work_item_id=request.work_item_id,
        category=category,
        material_check_id=request.material_check_result.check_id,
        status=status,
        claimed_amount_fen=claimed_amount_fen,
        required_rule_ids=required_rule_ids,
        executed_rule_ids=required_rule_ids,
        formula_code=formula_code,
        formula_expression=formula_expression,
        operands=operands,
        policy_limit_or_entitlement_fen=policy_limit_or_entitlement_fen,
        deduction_fen=deduction_fen,
        proposed_confirmable_amount_fen=proposed_confirmable_amount_fen,
        proposed_adjustment_fen=adjustment,
        requires_user_confirmation=bool(adjustment),
    )


def _transport_class_rule(
    request: SourceBackedCalculationRequest,
    catalog: SourceBackedRuleCatalog,
) -> TransportClassRule:
    traveler = request.application.traveler
    matches = [
        rule
        for rule in catalog.transport_class_rules
        if rule.funding_type == traveler.funding_type
        and rule.traveler_category == traveler.traveler_category
    ]
    if len(matches) != 1:
        raise ValueError("规则目录无法唯一确定交通席别规则")
    return matches[0]


def _transport_actual_rule(
    catalog: SourceBackedRuleCatalog,
    segment,
) -> TransportActualExpenseRule:
    matches = [
        rule
        for rule in catalog.transport_actual_expense_rules
        if segment.transport_mode in rule.transport_modes
        and (
            not rule.service_classes
            or segment.service_class in rule.service_classes
        )
    ]
    specific = [rule for rule in matches if rule.service_classes]
    selected = specific or [rule for rule in matches if not rule.service_classes]
    if len(selected) != 1:
        raise ValueError("规则目录无法唯一确定汽车或其他交通据实报销规则")
    return selected[0]


def _work_item_has_vehicle_rental(application, work_item_id: str) -> bool:
    return any(
        material.work_item_id == work_item_id
        and any(
            field.name == "transport_expense_kind"
            and field.value == "vehicle_rental"
            for field in material.key_fields
        )
        for material in application.materials
    )


def _lodging_rule(
    request: SourceBackedCalculationRequest,
    catalog: SourceBackedRuleCatalog,
) -> LodgingLimitRule:
    traveler = request.application.traveler
    city = request.application.lodging.city
    matches = []
    for rule in catalog.lodging_limit_rules:
        if rule.funding_type != traveler.funding_type:
            continue
        if rule.destination_scope == "named_cities" and city in rule.named_cities:
            matches.append(rule)
        if rule.destination_scope == "other_cities" and city not in rule.excluded_cities:
            matches.append(rule)
    if len(matches) != 1:
        raise ValueError("规则目录无法唯一确定住宿限额规则")
    return matches[0]


def _allowance_rule(
    catalog: SourceBackedRuleCatalog,
    rule_id: str,
) -> AllowanceTableRule:
    rule = catalog.rule_by_id(rule_id)
    if not isinstance(rule, AllowanceTableRule):
        raise ValueError(f"规则类型不是补助金额表：{rule_id}")
    return rule


def _claimed_amount(
    request: SourceBackedCalculationRequest,
    category: ExpenseInputCategory,
) -> int:
    application = request.application
    if category == "transport":
        return application.transport.claimed_amount_fen
    if category == "lodging":
        return application.lodging.claimed_amount_fen
    if category == "meals":
        return application.meals.claimed_amount_fen
    return application.local_transport.claimed_amount_fen


def _result(**payload) -> SourceBackedCalculationResult:
    serialized = json.dumps(
        {
            key: (
                [item.model_dump(mode="json") for item in value]
                if isinstance(value, tuple) and value and hasattr(value[0], "model_dump")
                else value
            )
            for key, value in payload.items()
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    calculation_id = f"source-calculation-{sha256(serialized.encode()).hexdigest()[:20]}"
    return SourceBackedCalculationResult(
        calculation_id=calculation_id,
        **payload,
    )
