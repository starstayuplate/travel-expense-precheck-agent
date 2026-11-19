from pydantic import ValidationError
import pytest

from app.models.rag_tool import Citation
from app.models.reimbursement_calculation import (
    ExpenseClaimLine,
    ReimbursementCalculationRequest,
    VerifiedNumericRule,
)
from app.services.reimbursement_calculator import (
    calculate_reimbursement,
)


def _citation(rule_id: str) -> Citation:
    return Citation(
        evidence_rank=1,
        document_id="DOC-PRECHECK",
        source_filename="precheck-policy.md",
        page_number=1,
        chunk_id=f"chunk-{rule_id}",
        snippet="合成开发规则：住宿上限为每晚350元。",
    )


def _lodging_rule(rule_id: str = "RULE-lodging") -> VerifiedNumericRule:
    return VerifiedNumericRule(
        rule_id=rule_id,
        category="lodging",
        limit_amount_fen=35_000,
        unit="per_night",
        citation=_citation(rule_id),
    )


def _request(claimed_amount_fen: int) -> ReimbursementCalculationRequest:
    return ReimbursementCalculationRequest(
        task_id="PRECHECK-calculation",
        material_check_id="material-check-complete",
        verified_rules=(_lodging_rule(),),
        claim_lines=(
            ExpenseClaimLine(
                claim_id="lodging-001",
                category="lodging",
                claimed_amount_fen=claimed_amount_fen,
                quantity=2,
            ),
        ),
    )


def test_precheck_07_amount_within_limit_needs_no_adjustment() -> None:
    result = calculate_reimbursement(_request(64_000))

    assert result.total_claimed_amount_fen == 64_000
    assert result.total_confirmable_amount_fen == 64_000
    assert result.total_adjustment_amount_fen == 0
    assert result.adjustment_required is False
    assert result.lines[0].policy_cap_fen == 70_000
    assert result.lines[0].citation.chunk_id == "chunk-RULE-lodging"


def test_precheck_08_amount_over_limit_requires_confirmation() -> None:
    result = calculate_reimbursement(_request(80_000))

    assert result.total_claimed_amount_fen == 80_000
    assert result.total_confirmable_amount_fen == 70_000
    assert result.total_adjustment_amount_fen == 10_000
    assert result.adjustment_required is True


def test_same_semantic_input_produces_stable_calculation_id() -> None:
    first = calculate_reimbursement(_request(64_000))
    second = calculate_reimbursement(_request(64_000))

    assert first.calculation_id == second.calculation_id


def test_missing_numeric_rule_fails_closed() -> None:
    with pytest.raises(ValidationError, match="必须且只能提供对应数字规则"):
        ReimbursementCalculationRequest(
            task_id="PRECHECK-missing-rule",
            material_check_id="material-check-complete",
            verified_rules=(_lodging_rule(),),
            claim_lines=(
                ExpenseClaimLine(
                    claim_id="transport-001",
                    category="transport",
                    claimed_amount_fen=10_000,
                ),
            ),
        )


def test_conflicting_rules_for_same_category_fail_closed() -> None:
    with pytest.raises(ValidationError, match="只能使用一条"):
        ReimbursementCalculationRequest(
            task_id="PRECHECK-conflicting-rules",
            material_check_id="material-check-complete",
            verified_rules=(
                _lodging_rule("RULE-lodging-a"),
                _lodging_rule("RULE-lodging-b"),
            ),
            claim_lines=(
                ExpenseClaimLine(
                    claim_id="lodging-conflict",
                    category="lodging",
                    claimed_amount_fen=60_000,
                    quantity=2,
                ),
            ),
        )


def test_per_trip_rule_rejects_multiple_quantity() -> None:
    rule = VerifiedNumericRule(
        rule_id="RULE-trip",
        category="transport",
        limit_amount_fen=50_000,
        unit="per_trip",
        citation=_citation("RULE-trip"),
    )
    with pytest.raises(ValidationError, match="quantity必须为1"):
        ReimbursementCalculationRequest(
            task_id="PRECHECK-trip-quantity",
            material_check_id="material-check-complete",
            verified_rules=(rule,),
            claim_lines=(
                ExpenseClaimLine(
                    claim_id="transport-trip",
                    category="transport",
                    claimed_amount_fen=60_000,
                    quantity=2,
                ),
            ),
        )


def test_incomplete_material_check_cannot_enter_calculator() -> None:
    with pytest.raises(ValidationError):
        ReimbursementCalculationRequest.model_validate(
            {
                "task_id": "PRECHECK-incomplete-materials",
                "material_check_id": "material-check-incomplete",
                "material_check_status": "incomplete",
                "verified_rules": [_lodging_rule().model_dump()],
                "claim_lines": [
                    ExpenseClaimLine(
                        claim_id="lodging-incomplete",
                        category="lodging",
                        claimed_amount_fen=60_000,
                        quantity=2,
                    ).model_dump()
                ],
            }
        )


def test_fractional_fen_and_unverified_rule_are_rejected() -> None:
    with pytest.raises(ValidationError):
        ExpenseClaimLine(
            claim_id="fractional-fen",
            category="lodging",
            claimed_amount_fen=10_000.5,
        )

    with pytest.raises(ValidationError):
        VerifiedNumericRule.model_validate(
            {
                "rule_id": "RULE-unverified",
                "verification_status": "candidate",
                "category": "lodging",
                "limit_amount_fen": 35_000,
                "unit": "per_night",
                "citation": _citation("RULE-unverified").model_dump(),
            }
        )

