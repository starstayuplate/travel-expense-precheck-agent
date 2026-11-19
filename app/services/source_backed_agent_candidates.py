"""Deterministically enumerate legal next actions for the V2 Agent."""

from __future__ import annotations

from hashlib import sha256
import json

from app.models.source_backed_agent_action import (
    PolicyPurpose,
    SourceBackedActionType,
    SourceBackedCandidateAction,
    SourceBackedCandidateSet,
    SourceBackedSelectionReason,
    UserInputKind,
)
from app.models.source_backed_agent_state import (
    SourceBackedAgentState,
    SourceBackedWorkItemState,
)
from app.models.source_backed_rule_catalog import SourceBackedRuleCatalog


_ACTION_ORDER: dict[SourceBackedActionType, int] = {
    "lookup_policy": 1,
    "check_materials": 2,
    "calculate_reimbursement": 3,
    "request_user_input": 4,
    "request_human_review": 5,
    "create_draft": 6,
    "get_operation_status": 7,
}


def enumerate_source_backed_agent_candidates(
    state: SourceBackedAgentState,
    *,
    catalog: SourceBackedRuleCatalog,
) -> SourceBackedCandidateSet:
    """Return the full safe action set without executing an action."""

    candidates: list[SourceBackedCandidateAction] = []
    if state.status == "operation_status_check":
        candidates.append(
            _candidate(
                state,
                action_type="get_operation_status",
                reasons=("recover_ambiguous_write",),
            )
        )
    elif state.status == "active":
        user_targets: dict[UserInputKind, set[str]] = {
            "missing_structured_fact": set(),
            "material_supplement": set(),
            "adjustment_confirmation": set(),
        }
        for item in sorted(state.work_items, key=lambda value: value.work_item_id):
            item_candidates, user_input_kind = _item_candidates(
                state=state,
                item=item,
                catalog=catalog,
            )
            candidates.extend(item_candidates)
            if user_input_kind is not None:
                user_targets[user_input_kind].add(item.work_item_id)

        for input_kind, target_ids in user_targets.items():
            if not target_ids:
                continue
            reasons: tuple[SourceBackedSelectionReason, ...] = (
                "minimize_user_interruptions",
                "resolve_required_fact",
            )
            candidates.append(
                _candidate(
                    state,
                    action_type="request_user_input",
                    target_ids=tuple(sorted(target_ids)),
                    user_input_kind=input_kind,
                    reasons=reasons,
                )
            )

        ready_ids = tuple(
            sorted(
                item.work_item_id
                for item in state.work_items
                if item.disposition == "ready_for_draft"
            )
        )
        if ready_ids and len(ready_ids) == len(state.work_items):
            candidates.append(
                _candidate(
                    state,
                    action_type="create_draft",
                    target_ids=ready_ids,
                    reasons=("complete_package_draft",),
                )
            )

    candidates.sort(
        key=lambda item: (
            _ACTION_ORDER[item.action_type],
            item.target_work_item_ids,
            item.policy_purpose or "",
            item.candidate_id,
        )
    )
    return SourceBackedCandidateSet(
        task_id=state.task_id,
        state_version=state.state_version,
        candidates=tuple(candidates),
    )


def _item_candidates(
    *,
    state: SourceBackedAgentState,
    item: SourceBackedWorkItemState,
    catalog: SourceBackedRuleCatalog,
) -> tuple[list[SourceBackedCandidateAction], UserInputKind | None]:
    if item.disposition != "active":
        return [], None
    target = (item.work_item_id,)

    if item.material_policy_result is None:
        return [
            _policy_candidate(
                state=state,
                item=item,
                catalog=catalog,
                purpose="material_requirements",
            )
        ], None

    material_policy = item.material_policy_result
    if material_policy.status != "rules_ready":
        candidates = [_human_review_candidate(state, item)]
        if material_policy.status == "tool_error":
            candidates.insert(
                0,
                _policy_candidate(
                    state=state,
                    item=item,
                    catalog=catalog,
                    purpose="material_requirements",
                ),
            )
        return candidates, None

    if item.material_result is None:
        return [
            _candidate(
                state,
                action_type="check_materials",
                target_ids=target,
                reasons=("advance_unblocked_item",),
            )
        ], None

    material = item.material_result
    if material.decision_status in {
        "blocked_missing_materials",
        "user_input_required",
    }:
        if state.material_gap_strategy == "route_to_review":
            return [_human_review_candidate(state, item)], None
        return [], "material_supplement"
    if (
        material.decision_status != "material_ready"
        and not material.allows_provisional_calculation
    ):
        return [_human_review_candidate(state, item)], None

    input_kind = _precalculation_input_kind(state, item)
    if input_kind is not None:
        return [], input_kind
    if _requires_human_review_before_calculation(state, item):
        return [_human_review_candidate(state, item)], None

    if item.calculation_policy_result is None:
        return [
            _policy_candidate(
                state=state,
                item=item,
                catalog=catalog,
                purpose="calculation_rules",
            )
        ], None

    calculation_policy = item.calculation_policy_result
    if calculation_policy.status != "rules_ready":
        candidates = [_human_review_candidate(state, item)]
        if calculation_policy.status == "tool_error":
            candidates.insert(
                0,
                _policy_candidate(
                    state=state,
                    item=item,
                    catalog=catalog,
                    purpose="calculation_rules",
                ),
            )
        return candidates, None

    if item.calculation_result is None:
        return [
            _candidate(
                state,
                action_type="calculate_reimbursement",
                target_ids=target,
                reasons=("advance_unblocked_item",),
            )
        ], None

    calculation = item.calculation_result
    if calculation.status == "blocked":
        user_blockers = {
            "train_service_type_missing",
            "local_transport_method_undecided",
            "covered_half_days_missing",
        }
        if any(blocker.code in user_blockers for blocker in calculation.blockers):
            return [], "missing_structured_fact"
        return [_human_review_candidate(state, item)], None
    if material.decision_status != "material_ready":
        return [_human_review_candidate(state, item)], None
    if item.adjustment_status == "pending_confirmation":
        return [], "adjustment_confirmation"
    return [], None


def _policy_candidate(
    *,
    state: SourceBackedAgentState,
    item: SourceBackedWorkItemState,
    catalog: SourceBackedRuleCatalog,
    purpose: PolicyPurpose,
) -> SourceBackedCandidateAction:
    requested_rule_ids = (
        _material_rule_ids(state, item, catalog)
        if purpose == "material_requirements"
        else _calculation_rule_ids(state, item, catalog)
    )
    return _candidate(
        state,
        action_type="lookup_policy",
        target_ids=(item.work_item_id,),
        policy_purpose=purpose,
        requested_rule_ids=requested_rule_ids,
        reasons=(
            "advance_unblocked_item",
            "resolve_governance_block",
        ),
    )


def _material_rule_ids(
    state: SourceBackedAgentState,
    item: SourceBackedWorkItemState,
    catalog: SourceBackedRuleCatalog,
) -> tuple[str, ...]:
    category_rules = tuple(
        rule for rule in catalog.material_rules if rule.category == item.category
    )
    if item.category == "lodging":
        lodging = state.application.lodging
        invoice_fields = lodging.invoice_fields
        invoice_needs_detail = invoice_fields is None or not all(
            (
                invoice_fields.dates_present,
                invoice_fields.occupant_count_present,
                invoice_fields.unit_price_present,
            )
        )
        active_triggers = {"always"}
        if invoice_needs_detail:
            active_triggers.add("lodging_invoice_missing_required_fields")
        if lodging.designated_hotel_exception_claimed:
            active_triggers.add("special_approval_or_exception_claimed")
        rule_ids = tuple(
            rule.rule_id for rule in category_rules if rule.trigger in active_triggers
        )
    elif item.category == "meals":
        active_triggers = {"always"}
        if state.application.trip.scenario in {"conference", "training"}:
            active_triggers.add("conference_or_training_fee_claimed")
        rule_ids = tuple(
            rule.rule_id for rule in category_rules if rule.trigger in active_triggers
        )
    else:
        rule_ids = tuple(rule.rule_id for rule in category_rules)
    if not rule_ids:
        raise ValueError(f"规则目录缺少材料规则：{item.category}")
    return rule_ids


def _calculation_rule_ids(
    state: SourceBackedAgentState,
    item: SourceBackedWorkItemState,
    catalog: SourceBackedRuleCatalog,
) -> tuple[str, ...]:
    application = state.application
    if item.category == "transport":
        traveler = application.traveler
        class_rule = next(
            (
                rule
                for rule in catalog.transport_class_rules
                if rule.funding_type == traveler.funding_type
                and rule.traveler_category == traveler.traveler_category
            ),
            None,
        )
        if class_rule is None:
            raise ValueError("规则目录缺少适用的交通席别规则")
        ids: list[str] = []
        if any(
            segment.transport_mode in {"train", "air", "ship"}
            for segment in application.transport.segments
        ):
            ids.append(class_rule.rule_id)
        if any(
            segment.transport_mode in {"bus", "other"}
            for segment in application.transport.segments
        ):
            for segment in application.transport.segments:
                if segment.transport_mode not in {"bus", "other"}:
                    continue
                ids.append(_transport_actual_rule(catalog, segment).rule_id)
        return tuple(dict.fromkeys(ids))

    if item.category == "lodging":
        traveler = application.traveler
        city = application.lodging.city
        matches = [
            rule
            for rule in catalog.lodging_limit_rules
            if rule.funding_type == traveler.funding_type
            and (
                (
                    rule.destination_scope == "named_cities"
                    and city in rule.named_cities
                )
                or (
                    rule.destination_scope == "other_cities"
                    and city not in rule.excluded_cities
                )
            )
        ]
        if len(matches) != 1:
            raise ValueError("规则目录无法唯一确定住宿规则")
        return (matches[0].rule_id,)

    if item.category == "meals":
        ids = ["RULE-MEAL-DAILY-ALLOWANCE", "RULE-NATURAL-DAYS-INCLUSIVE"]
        if (
            application.meals.provided_meals
            or application.meals.covered_regular_meal_person_count
        ):
            ids.append("RULE-MEAL-COVERED-REGULAR-MEAL-DEDUCTION")
        if any(
            meal.meal_type == "breakfast" and meal.provider == "lodging"
            for meal in application.meals.provided_meals
        ):
            ids.append("RULE-LODGING-BREAKFAST-NO-MEAL-DEDUCTION")
        return tuple(ids)

    local = application.local_transport
    ids = ["RULE-LOCAL-TRANSPORT-METHOD-EXCLUSIVE"]
    if _work_item_has_vehicle_rental(application, item.work_item_id):
        ids.append("RULE-TRANSPORT-RENTAL-ACTUAL")
    if local.reimbursement_method == "daily_allowance":
        ids.extend(
            (
                "RULE-LOCAL-TRANSPORT-DAILY-ALLOWANCE",
                "RULE-NATURAL-DAYS-INCLUSIVE",
            )
        )
        if local.covered_by_other_party_half_days:
            ids.append("RULE-LOCAL-TRANSPORT-COVERED-HALF-DAY-DEDUCTION")
    return tuple(ids)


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


def _transport_actual_rule(catalog, segment):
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


def _precalculation_input_kind(
    state: SourceBackedAgentState,
    item: SourceBackedWorkItemState,
) -> UserInputKind | None:
    application = state.application
    if item.category == "transport" and any(
        segment.transport_mode == "train" and segment.train_service_type is None
        for segment in application.transport.segments
    ):
        return "missing_structured_fact"
    if item.category == "local_transport":
        local = application.local_transport
        if local.reimbursement_method == "undecided":
            return "missing_structured_fact"
        if (
            local.reimbursement_method == "daily_allowance"
            and local.covered_by_other_party_half_days is None
        ):
            return "missing_structured_fact"
    return None


def _requires_human_review_before_calculation(
    state: SourceBackedAgentState,
    item: SourceBackedWorkItemState,
) -> bool:
    application = state.application
    if item.category == "transport":
        return any(
            segment.paid_by_other_party
            or segment.had_refund_or_change
            or segment.exceeds_declared_standard
            for segment in application.transport.segments
        )
    if item.category == "lodging":
        return application.lodging.designated_hotel_exception_claimed
    if item.category == "meals":
        return any(
            meal.reception_work_meal_exception_claimed
            for meal in application.meals.provided_meals
        )
    return False


def _human_review_candidate(
    state: SourceBackedAgentState,
    item: SourceBackedWorkItemState,
) -> SourceBackedCandidateAction:
    return _candidate(
        state,
        action_type="request_human_review",
        target_ids=(item.work_item_id,),
        reasons=("resolve_governance_block",),
    )


def _candidate(
    state: SourceBackedAgentState,
    *,
    action_type: SourceBackedActionType,
    target_ids: tuple[str, ...] = (),
    policy_purpose: PolicyPurpose | None = None,
    requested_rule_ids: tuple[str, ...] = (),
    user_input_kind: UserInputKind | None = None,
    reasons: tuple[SourceBackedSelectionReason, ...],
) -> SourceBackedCandidateAction:
    ordered_targets = tuple(sorted(target_ids))
    identity = json.dumps(
        {
            "task_id": state.task_id,
            "state_version": state.state_version,
            "action_type": action_type,
            "targets": ordered_targets,
            "policy_purpose": policy_purpose,
            "requested_rule_ids": requested_rule_ids,
            "user_input_kind": user_input_kind,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    candidate_id = f"source-cand-{sha256(identity.encode()).hexdigest()[:24]}"
    return SourceBackedCandidateAction(
        candidate_id=candidate_id,
        task_id=state.task_id,
        state_version=state.state_version,
        action_type=action_type,
        target_work_item_ids=ordered_targets,
        policy_purpose=policy_purpose,
        requested_rule_ids=requested_rule_ids,
        user_input_kind=user_input_kind,
        allowed_reason_codes=reasons,
    )
