"""Precheck deterministic integer-fen reimbursement calculator."""

from hashlib import sha256
import json

from app.models.reimbursement_calculation import (
    ReimbursementCalculationRequest,
    ReimbursementCalculationResult,
    ReimbursementLineResult,
)


def _calculation_id(
    request: ReimbursementCalculationRequest,
) -> str:
    payload = {
        "task_id": request.task_id,
        "material_check_id": request.material_check_id,
        "rules": sorted(
            (
                rule.model_dump(mode="json")
                for rule in request.verified_rules
            ),
            key=lambda item: item["rule_id"],
        ),
        "claims": sorted(
            (
                line.model_dump(mode="json") for line in request.claim_lines
            ),
            key=lambda item: item["claim_id"],
        ),
    }
    digest = sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return f"calculation-{digest[:20]}"


def calculate_reimbursement(
    request: ReimbursementCalculationRequest,
) -> ReimbursementCalculationResult:
    """Apply exactly one reviewed numeric rule to each claim category."""

    rules_by_category = {
        rule.category: rule for rule in request.verified_rules
    }
    lines: list[ReimbursementLineResult] = []
    for claim in request.claim_lines:
        rule = rules_by_category[claim.category]
        policy_cap = rule.limit_amount_fen * claim.quantity
        confirmable = min(claim.claimed_amount_fen, policy_cap)
        adjustment = claim.claimed_amount_fen - confirmable
        lines.append(
            ReimbursementLineResult(
                claim_id=claim.claim_id,
                category=claim.category,
                claimed_amount_fen=claim.claimed_amount_fen,
                rule_id=rule.rule_id,
                limit_amount_fen=rule.limit_amount_fen,
                unit=rule.unit,
                quantity=claim.quantity,
                policy_cap_fen=policy_cap,
                confirmable_amount_fen=confirmable,
                adjustment_amount_fen=adjustment,
                citation=rule.citation,
            )
        )

    total_claimed = sum(line.claimed_amount_fen for line in lines)
    total_confirmable = sum(
        line.confirmable_amount_fen for line in lines
    )
    total_adjustment = sum(line.adjustment_amount_fen for line in lines)
    return ReimbursementCalculationResult(
        calculation_id=_calculation_id(request),
        task_id=request.task_id,
        material_check_id=request.material_check_id,
        lines=tuple(lines),
        total_claimed_amount_fen=total_claimed,
        total_confirmable_amount_fen=total_confirmable,
        total_adjustment_amount_fen=total_adjustment,
        adjustment_required=total_adjustment > 0,
    )

