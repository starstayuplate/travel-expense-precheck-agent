from datetime import date, datetime, timezone

from pydantic import ValidationError
import pytest

from app.models.material_check import (
    MaterialCheckRequest,
    ProvidedMaterial,
    VerifiedMaterialRule,
)
from app.models.precheck_draft import (
    ConfirmedTripFacts,
    DraftCreateRequest,
)
from app.models.rag_tool import Citation
from app.models.reimbursement_calculation import (
    ExpenseClaimLine,
    ReimbursementCalculationRequest,
    VerifiedNumericRule,
)
from app.services.material_checker import check_materials
from app.services.precheck_draft_store import (
    DraftOperationConflict,
    InMemoryPrecheckDraftStore,
)
from app.services.reimbursement_calculator import (
    calculate_reimbursement,
)


FIXED_NOW = datetime(2026, 10, 22, 10, 0, tzinfo=timezone.utc)


def _citation(rule_id: str) -> Citation:
    return Citation(
        evidence_rank=1,
        document_id="DOC-PRECHECK",
        source_filename="precheck-policy.md",
        page_number=1,
        chunk_id=f"chunk-{rule_id}",
        snippet="合成开发规则。",
    )


def _draft_request(
    *,
    task_id: str = "PRECHECK-07",
    operation_id: str = "operation-precheck-07",
    claimed_amount_fen: int = 64_000,
    adjustment_confirmed: bool = False,
    state_version: int = 1,
) -> DraftCreateRequest:
    material_result = check_materials(
        MaterialCheckRequest(
            task_id=task_id,
            verified_rules=(
                VerifiedMaterialRule(
                    rule_id="RULE-material",
                    required_material_codes=("lodging_invoice",),
                    citation=_citation("RULE-material"),
                ),
            ),
            provided_materials=(
                ProvidedMaterial(
                    material_id="invoice-001",
                    material_code="lodging_invoice",
                    verification_status="verified",
                ),
            ),
        )
    )
    calculation_result = calculate_reimbursement(
        ReimbursementCalculationRequest(
            task_id=task_id,
            material_check_id=material_result.check_id,
            verified_rules=(
                VerifiedNumericRule(
                    rule_id="RULE-amount",
                    category="lodging",
                    limit_amount_fen=35_000,
                    unit="per_night",
                    citation=_citation("RULE-amount"),
                ),
            ),
            claim_lines=(
                ExpenseClaimLine(
                    claim_id="lodging-001",
                    category="lodging",
                    claimed_amount_fen=claimed_amount_fen,
                    quantity=2,
                ),
            ),
        )
    )
    return DraftCreateRequest(
        task_id=task_id,
        operation_id=operation_id,
        state_version=state_version,
        confirmed_facts=ConfirmedTripFacts(
            traveler_role="合成岗位A",
            destination="示例城市",
            funding_type="示例经费",
            trip_start=date(2026, 10, 1),
            trip_end=date(2026, 10, 2),
            purpose="合成开发测试",
        ),
        policy_rule_ids=("RULE-material", "RULE-amount"),
        material_result=material_result,
        calculation_result=calculation_result,
        adjustment_confirmed=adjustment_confirmed,
    )


def test_precheck_07_creates_simulated_draft_after_all_prerequisites() -> None:
    store = InMemoryPrecheckDraftStore(clock=lambda: FIXED_NOW)

    receipt = store.create_draft(_draft_request())

    assert receipt.status == "draft_created"
    assert receipt.total_confirmable_amount_fen == 64_000
    assert receipt.total_adjustment_amount_fen == 0
    assert receipt.created_at == FIXED_NOW
    assert store.draft_count == 1


def test_same_operation_and_payload_return_same_draft() -> None:
    store = InMemoryPrecheckDraftStore(clock=lambda: FIXED_NOW)
    request = _draft_request()

    first = store.create_draft(request)
    second = store.create_draft(request)

    assert second == first
    assert store.draft_count == 1


def test_same_operation_with_changed_payload_is_conflict() -> None:
    store = InMemoryPrecheckDraftStore(clock=lambda: FIXED_NOW)
    store.create_draft(_draft_request(state_version=1))

    with pytest.raises(DraftOperationConflict, match="不同草稿内容"):
        store.create_draft(_draft_request(state_version=2))

    assert store.draft_count == 1


def test_precheck_08_adjustment_requires_explicit_confirmation() -> None:
    with pytest.raises(ValidationError, match="必须先取得用户确认"):
        _draft_request(claimed_amount_fen=80_000)

    store = InMemoryPrecheckDraftStore(clock=lambda: FIXED_NOW)
    receipt = store.create_draft(
        _draft_request(
            claimed_amount_fen=80_000,
            adjustment_confirmed=True,
        )
    )

    assert receipt.total_confirmable_amount_fen == 70_000
    assert receipt.total_adjustment_amount_fen == 10_000


def test_incomplete_material_result_cannot_create_request() -> None:
    valid = _draft_request()
    incomplete = check_materials(
        MaterialCheckRequest(
            task_id=valid.task_id,
            verified_rules=(
                VerifiedMaterialRule(
                    rule_id="RULE-missing",
                    required_material_codes=("prior_approval",),
                    citation=_citation("RULE-missing"),
                ),
            ),
        )
    )
    payload = valid.model_dump()
    payload["material_result"] = incomplete

    with pytest.raises(ValidationError, match="材料检查未完成"):
        DraftCreateRequest.model_validate(payload)


def test_calculation_must_reference_same_material_check() -> None:
    valid = _draft_request()
    payload = valid.model_dump()
    payload["calculation_result"]["material_check_id"] = (
        "material-check-other"
    )

    with pytest.raises(ValidationError, match="没有使用当前材料检查结果"):
        DraftCreateRequest.model_validate(payload)


def test_upstream_policy_rule_ids_must_be_preserved() -> None:
    valid = _draft_request()
    payload = valid.model_dump()
    payload["policy_rule_ids"] = ["RULE-material"]

    with pytest.raises(ValidationError, match="完整记录"):
        DraftCreateRequest.model_validate(payload)


def test_store_has_no_formal_submission_capability() -> None:
    store = InMemoryPrecheckDraftStore(clock=lambda: FIXED_NOW)

    assert not hasattr(store, "submit")
    assert not hasattr(store, "pay")

