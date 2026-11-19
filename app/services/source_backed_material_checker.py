"""Deterministic dynamic-material checker for PRECHECK-AGENT-02."""

from __future__ import annotations

from hashlib import sha256
import json
import re

from app.models.source_backed_material_check import (
    MaterialCheckIssue,
    MaterialDecisionStatus,
    MaterialRuleEvaluation,
    MaterialStructuralStatus,
    SourceBackedMaterialCheckRequest,
    SourceBackedMaterialCheckResult,
)
from app.models.source_backed_precheck_input import (
    ExpenseInputCategory,
    MaterialRiskFlag,
    TravelMaterialInput,
)
from app.models.source_backed_rule_catalog import (
    MaterialRequirementRule,
    SourceBackedRuleCatalog,
)


_USER_INPUT_RISKS = {"missing_required_field", "unreadable"}
_HUMAN_REVIEW_RISKS = {
    "suspected_duplicate",
    "inconsistent_amount",
    "possible_alteration",
    "user_declared_fact",
    "other",
}


def check_source_backed_materials(
    request: SourceBackedMaterialCheckRequest,
    *,
    catalog: SourceBackedRuleCatalog,
) -> SourceBackedMaterialCheckResult:
    """Check one work item without interpreting free text as a rule."""

    category = _category_for_work_item(request)
    materials = tuple(
        item
        for item in request.application.materials
        if item.work_item_id == request.work_item_id
    )

    policy = request.policy_lookup_result
    if policy.retrieval_status != "evidence_retrieved":
        return _policy_blocked_result(
            request=request,
            category=category,
            materials=materials,
            issue_code="policy_evidence_unavailable",
        )

    selected_rules: list[MaterialRequirementRule] = []
    non_material_rule_ids: list[str] = []
    for rule_id in policy.matched_rule_ids:
        try:
            rule = catalog.rule_by_id(rule_id)
        except KeyError:
            non_material_rule_ids.append(rule_id)
            continue
        if isinstance(rule, MaterialRequirementRule):
            if rule.category == category:
                selected_rules.append(rule)
        else:
            non_material_rule_ids.append(rule_id)

    if not selected_rules:
        issue_code = (
            "matched_rule_not_material_rule"
            if non_material_rule_ids
            else "no_matched_material_rule"
        )
        return _policy_blocked_result(
            request=request,
            category=category,
            materials=materials,
            issue_code=issue_code,
        )

    triggered_taxi_risks = _detect_taxi_risks(request)
    evaluations: list[MaterialRuleEvaluation] = []
    issues: list[MaterialCheckIssue] = []
    expected_material_types: set[str] = set()

    for rule in selected_rules:
        expected_material_types.update(rule.required_all)
        expected_material_types.update(rule.required_any)
        triggered = _rule_is_triggered(
            rule=rule,
            request=request,
            taxi_risks=triggered_taxi_risks,
        )
        source_execution_allowed = (
            rule.rule_id in policy.executable_rule_ids
            and catalog.automatic_execution_allowed(rule.rule_id)
        )
        if not triggered:
            evaluations.append(
                MaterialRuleEvaluation(
                    rule_id=rule.rule_id,
                    rule_version=rule.rule_version,
                    category=rule.category,
                    trigger=rule.trigger,
                    triggered=False,
                    status="not_applicable",
                    source_execution_allowed=source_execution_allowed,
                    evidence_ids=rule.evidence_ids,
                )
            )
            continue

        present_materials = tuple(item for item in materials if item.present)
        provided_types = {item.material_type for item in present_materials}
        provided_ids = tuple(
            item.material_id
            for item in present_materials
            if item.material_type in set(rule.required_all) | set(rule.required_any)
        )

        missing_types: list[str] = [
            item for item in rule.required_all if item not in provided_types
        ]
        if rule.required_any and not provided_types.intersection(rule.required_any):
            missing_types.extend(rule.required_any)

        missing_key_fields = _missing_key_fields(
            rule=rule,
            request=request,
            materials=present_materials,
        )
        explanation_present = any(
            item.user_note is not None and bool(item.user_note.strip())
            for item in materials
        )

        if missing_types or missing_key_fields:
            evaluation_status = "missing"
            if missing_types:
                issues.append(
                    MaterialCheckIssue(
                        code="missing_required_material",
                        severity="blocking",
                        rule_id=rule.rule_id,
                        material_ids=provided_ids,
                    )
                )
            if missing_key_fields:
                issues.append(
                    MaterialCheckIssue(
                        code="missing_required_key_field",
                        severity="blocking",
                        rule_id=rule.rule_id,
                        material_ids=provided_ids,
                    )
                )
        elif rule.requires_user_explanation and not explanation_present:
            evaluation_status = "needs_user_input"
            issues.append(
                MaterialCheckIssue(
                    code="user_explanation_required",
                    severity="user_input",
                    rule_id=rule.rule_id,
                    material_ids=tuple(item.material_id for item in materials),
                )
            )
        else:
            evaluation_status = "satisfied"

        if not source_execution_allowed:
            issues.append(
                MaterialCheckIssue(
                    code="rule_not_currently_executable",
                    severity="human_review",
                    rule_id=rule.rule_id,
                )
            )

        evaluations.append(
            MaterialRuleEvaluation(
                rule_id=rule.rule_id,
                rule_version=rule.rule_version,
                category=rule.category,
                trigger=rule.trigger,
                triggered=True,
                status=evaluation_status,
                source_execution_allowed=source_execution_allowed,
                evidence_ids=rule.evidence_ids,
                provided_material_ids=provided_ids,
                missing_material_types=tuple(dict.fromkeys(missing_types)),
                missing_key_fields=tuple(missing_key_fields),
                explanation_present=explanation_present,
            )
        )

    reported_risks = _reported_risk_flags(request, materials)
    user_input_risks = tuple(
        flag for flag in reported_risks if flag in _USER_INPUT_RISKS
    )
    human_review_risks = tuple(
        flag for flag in reported_risks if flag in _HUMAN_REVIEW_RISKS
    )
    if user_input_risks:
        issues.append(
            MaterialCheckIssue(
                code="reported_material_risk",
                severity="user_input",
                material_ids=tuple(item.material_id for item in materials),
                risk_flags=user_input_risks,
            )
        )
    if human_review_risks:
        issues.append(
            MaterialCheckIssue(
                code="reported_material_risk",
                severity="human_review",
                material_ids=tuple(item.material_id for item in materials),
                risk_flags=human_review_risks,
            )
        )
    for material in materials:
        verification_status = material.invoice_verification_status
        if verification_status == "not_verified":
            issues.append(
                MaterialCheckIssue(
                    code="invoice_verification_failed",
                    severity="human_review",
                    material_ids=(material.material_id,),
                )
            )
        elif verification_status in {
            "not_configured",
            "insufficient_fields",
            "inconclusive",
        }:
            issues.append(
                MaterialCheckIssue(
                    code="invoice_verification_pending",
                    severity="human_review",
                    material_ids=(material.material_id,),
                )
            )
    for risk_code in triggered_taxi_risks:
        issues.append(
            MaterialCheckIssue(
                code=risk_code,
                severity="human_review",
                material_ids=tuple(item.material_id for item in materials),
            )
        )

    structural_status, decision_status = _derive_statuses(
        evaluations=evaluations,
        issues=issues,
    )
    unexpected_material_ids = tuple(
        item.material_id
        for item in materials
        if item.present and item.material_type not in expected_material_types
    )
    result_payload = {
        "task_id": request.task_id,
        "work_item_id": request.work_item_id,
        "category": category,
        "structural_status": structural_status,
        "decision_status": decision_status,
        "policy_lookup_status": policy.status,
        "evaluations": [item.model_dump(mode="json") for item in evaluations],
        "issues": [item.model_dump(mode="json") for item in issues],
        "checked_material_ids": sorted(item.material_id for item in materials),
        "unexpected_material_ids": sorted(unexpected_material_ids),
    }
    check_id = _check_id(result_payload)
    return SourceBackedMaterialCheckResult(
        check_id=check_id,
        task_id=request.task_id,
        work_item_id=request.work_item_id,
        category=category,
        structural_status=structural_status,
        decision_status=decision_status,
        materials_allow_draft_entry=decision_status == "material_ready",
        policy_lookup_status=policy.status,
        evaluated_rule_ids=tuple(rule.rule_id for rule in selected_rules),
        evaluations=tuple(evaluations),
        issues=tuple(issues),
        checked_material_ids=tuple(
            sorted(item.material_id for item in materials)
        ),
        unexpected_material_ids=tuple(sorted(unexpected_material_ids)),
    )


def _category_for_work_item(
    request: SourceBackedMaterialCheckRequest,
) -> ExpenseInputCategory:
    application = request.application
    mapping: dict[str, ExpenseInputCategory] = {
        application.transport.work_item_id: "transport",
        application.lodging.work_item_id: "lodging",
        application.meals.work_item_id: "meals",
        application.local_transport.work_item_id: "local_transport",
    }
    return mapping[request.work_item_id]


def _rule_is_triggered(
    *,
    rule: MaterialRequirementRule,
    request: SourceBackedMaterialCheckRequest,
    taxi_risks: tuple[str, ...],
) -> bool:
    application = request.application
    if rule.trigger == "always":
        return True
    if rule.trigger == "lodging_invoice_missing_required_fields":
        fields = application.lodging.invoice_fields
        return fields is None or not all(
            (
                fields.dates_present,
                fields.occupant_count_present,
                fields.unit_price_present,
            )
        )
    if rule.trigger == "local_transport_actual_expense":
        return application.local_transport.reimbursement_method == "actual_expense"
    if rule.trigger == "ride_hailing_actual_expense":
        return (
            application.local_transport.reimbursement_method == "actual_expense"
            and any(
                item.transport_mode == "ride_hailing"
                for item in application.local_transport.receipts
            )
        )
    if rule.trigger == "taxi_sequence_or_same_day_same_plate_risk":
        return bool(taxi_risks) or "suspected_duplicate" in _reported_risk_flags(
            request,
            tuple(
                item
                for item in application.materials
                if item.work_item_id == request.work_item_id
            ),
        )
    if rule.trigger == "conference_or_training_fee_claimed":
        # The V2 first scope has no conference/training-fee work item.
        return False
    if rule.trigger == "special_approval_or_exception_claimed":
        return application.lodging.designated_hotel_exception_claimed
    raise ValueError(f"未实现的材料规则触发器：{rule.trigger}")


def _missing_key_fields(
    *,
    rule: MaterialRequirementRule,
    request: SourceBackedMaterialCheckRequest,
    materials: tuple[TravelMaterialInput, ...],
) -> tuple[str, ...]:
    if not rule.required_key_fields:
        return ()
    accepted_material_types = set(rule.required_all) | set(rule.required_any)
    if rule.category == "lodging" and rule.trigger == "always":
        accepted_material_types.update(
            {"lodging_itemized_bill", "lodging_order"}
        )
    available_fields = {
        field.name
        for material in materials
        if material.material_type in accepted_material_types
        for field in material.key_fields
        if field.value is not False and str(field.value).strip()
    }
    if rule.category == "lodging" and request.application.lodging.invoice_fields:
        invoice_fields = request.application.lodging.invoice_fields
        if invoice_fields.dates_present:
            available_fields.add("dates_or_time")
        if invoice_fields.occupant_count_present:
            available_fields.add("occupant_or_room_count")
        if invoice_fields.unit_price_present:
            available_fields.add("unit_price")
    return tuple(
        item for item in rule.required_key_fields if item not in available_fields
    )


def _reported_risk_flags(
    request: SourceBackedMaterialCheckRequest,
    materials: tuple[TravelMaterialInput, ...],
) -> tuple[MaterialRiskFlag, ...]:
    flags: list[MaterialRiskFlag] = []
    for material in materials:
        flags.extend(material.preprocessing_risk_flags)
    if request.work_item_id == request.application.local_transport.work_item_id:
        flags.extend(request.application.local_transport.user_reported_risk_flags)
    extracted_amounts = _extracted_amounts(materials)
    if extracted_amounts:
        category = _category_for_work_item(request)
        claimed_amount = {
            "transport": request.application.transport.claimed_amount_fen,
            "lodging": request.application.lodging.claimed_amount_fen,
            "meals": request.application.meals.claimed_amount_fen,
            "local_transport": (
                request.application.local_transport.claimed_amount_fen
            ),
        }[category]
        if sum(extracted_amounts) != claimed_amount:
            flags.append("inconsistent_amount")
    return tuple(dict.fromkeys(flags))


def _extracted_amounts(
    materials: tuple[TravelMaterialInput, ...],
) -> tuple[int, ...]:
    values: list[int] = []
    for material in materials:
        for field in material.key_fields:
            if (
                field.name in {
                    "ticket_amount_fen",
                    "invoice_amount_fen",
                    "document_amount_fen",
                }
                and isinstance(field.value, int)
                and not isinstance(field.value, bool)
            ):
                values.append(field.value)
    return tuple(values)


def _detect_taxi_risks(
    request: SourceBackedMaterialCheckRequest,
) -> tuple[str, ...]:
    if request.work_item_id != request.application.local_transport.work_item_id:
        return ()
    taxi_receipts = [
        item
        for item in request.application.local_transport.receipts
        if item.transport_mode == "taxi"
    ]
    risks: list[str] = []
    date_plate_keys = [
        (item.travel_date, item.license_plate)
        for item in taxi_receipts
        if item.license_plate
    ]
    if len(date_plate_keys) != len(set(date_plate_keys)):
        risks.append("same_day_same_plate_risk")

    ticket_numbers = [
        _numeric_suffix(item.ticket_number)
        for item in taxi_receipts
        if item.ticket_number
    ]
    numeric_ticket_numbers = sorted(
        item for item in ticket_numbers if item is not None
    )
    if any(
        right - left == 1
        for left, right in zip(
            numeric_ticket_numbers,
            numeric_ticket_numbers[1:],
            strict=False,
        )
    ):
        risks.append("consecutive_ticket_number_risk")
    return tuple(risks)


def _numeric_suffix(value: str | None) -> int | None:
    if value is None:
        return None
    match = re.search(r"(\d+)$", value)
    return int(match.group(1)) if match else None


def _derive_statuses(
    *,
    evaluations: list[MaterialRuleEvaluation],
    issues: list[MaterialCheckIssue],
) -> tuple[MaterialStructuralStatus, MaterialDecisionStatus]:
    evaluation_statuses = {item.status for item in evaluations if item.triggered}
    severities = {item.severity for item in issues}
    has_material_review_risk = any(
        item.severity == "human_review"
        and item.code != "rule_not_currently_executable"
        for item in issues
    )
    has_source_execution_block = any(
        item.code == "rule_not_currently_executable" for item in issues
    )
    if "missing" in evaluation_statuses:
        return "incomplete", "blocked_missing_materials"
    if "needs_user_input" in evaluation_statuses or "user_input" in severities:
        return "needs_input", "user_input_required"
    if has_material_review_risk:
        return "needs_review", "human_review_required"
    if has_source_execution_block:
        return "complete", "human_review_required"
    return "complete", "material_ready"


def _policy_blocked_result(
    *,
    request: SourceBackedMaterialCheckRequest,
    category: ExpenseInputCategory,
    materials: tuple[TravelMaterialInput, ...],
    issue_code: str,
) -> SourceBackedMaterialCheckResult:
    issue = MaterialCheckIssue(
        code=issue_code,
        severity="blocking",
    )
    payload = {
        "task_id": request.task_id,
        "work_item_id": request.work_item_id,
        "category": category,
        "issue": issue.model_dump(mode="json"),
    }
    return SourceBackedMaterialCheckResult(
        check_id=_check_id(payload),
        task_id=request.task_id,
        work_item_id=request.work_item_id,
        category=category,
        structural_status="not_checked",
        decision_status="policy_blocked",
        materials_allow_draft_entry=False,
        policy_lookup_status=request.policy_lookup_result.status,
        issues=(issue,),
        checked_material_ids=tuple(
            sorted(item.material_id for item in materials)
        ),
    )


def _check_id(payload: object) -> str:
    digest = sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return f"source-material-check-{digest[:20]}"
