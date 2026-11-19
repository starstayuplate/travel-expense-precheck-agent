from datetime import date, datetime, timezone

import pytest
from pydantic import ValidationError

from app.models.agentic_precheck_draft import (
    AgenticAdjustmentConfirmationRecord,
    AgenticDraftCreateRequest,
    AgenticDraftDeferredItem,
    AgenticDraftIncludedItem,
    AgenticDraftReceipt,
)
from app.models.agentic_precheck_operation import (
    AgenticDraftOperationStatusRequest,
)
from app.models.material_check import (
    MaterialCheckRequest,
    ProvidedMaterial,
    VerifiedMaterialRule,
)
from app.models.precheck_draft import ConfirmedTripFacts
from app.models.rag_tool import Citation
from app.models.reimbursement_calculation import (
    ExpenseClaimLine,
    ReimbursementCalculationRequest,
    VerifiedNumericRule,
)
from app.services.material_checker import check_materials
from app.services.agentic_precheck_draft_store import (
    AgenticDraftOperationConflict,
    AgenticDraftResponseTimeout,
    InMemoryAgenticPrecheckDraftStore,
)
from app.services.reimbursement_calculator import calculate_reimbursement


TASK_ID = "PRECHECK-AGENT-01"
STATE_VERSION = 10
FIXED_NOW = datetime(2026, 10, 22, 10, 0, tzinfo=timezone.utc)


def _included_item(
    *,
    work_item_id: str,
    category: str,
    material_code: str,
    claimed_amount_fen: int,
    limit_amount_fen: int,
) -> tuple[AgenticDraftIncludedItem, tuple[str, str]]:
    slug = work_item_id.lower()
    citation = Citation(
        evidence_rank=1,
        document_id="policy-agentic-draft",
        source_filename="policy-agentic-draft.md",
        page_number=1,
        chunk_id=f"chunk-{slug}",
        snippet="合成规则，仅用于包级模拟草稿测试。",
    )
    material_rule_id = f"RULE-{slug}-material"
    amount_rule_id = f"RULE-{slug}-amount"
    material_result = check_materials(
        MaterialCheckRequest(
            task_id=TASK_ID,
            verified_rules=(
                VerifiedMaterialRule(
                    rule_id=material_rule_id,
                    required_material_codes=(material_code,),
                    citation=citation,
                ),
            ),
            provided_materials=(
                ProvidedMaterial(
                    material_id=f"material-{slug}",
                    material_code=material_code,
                    verification_status="verified",
                ),
            ),
        )
    )
    calculation_result = calculate_reimbursement(
        ReimbursementCalculationRequest(
            task_id=TASK_ID,
            material_check_id=material_result.check_id,
            verified_rules=(
                VerifiedNumericRule(
                    rule_id=amount_rule_id,
                    category=category,
                    limit_amount_fen=limit_amount_fen,
                    unit="per_item",
                    citation=citation,
                ),
            ),
            claim_lines=(
                ExpenseClaimLine(
                    claim_id=f"claim-{slug}",
                    category=category,
                    claimed_amount_fen=claimed_amount_fen,
                ),
            ),
        )
    )
    return (
        AgenticDraftIncludedItem(
            work_item_id=work_item_id,
            material_result=material_result,
            calculation_result=calculation_result,
        ),
        (material_rule_id, amount_rule_id),
    )


def _valid_request() -> AgenticDraftCreateRequest:
    rail, rail_rules = _included_item(
        work_item_id="ITEM-RAIL-01",
        category="transport",
        material_code="transport_ticket",
        claimed_amount_fen=45_000,
        limit_amount_fen=100_000,
    )
    hotel, hotel_rules = _included_item(
        work_item_id="ITEM-HOTEL-01",
        category="lodging",
        material_code="lodging_invoice",
        claimed_amount_fen=128_000,
        limit_amount_fen=100_000,
    )
    meal, meal_rules = _included_item(
        work_item_id="ITEM-MEAL-01",
        category="meals",
        material_code="travel_itinerary",
        claimed_amount_fen=26_000,
        limit_amount_fen=30_000,
    )
    return AgenticDraftCreateRequest(
        task_id=TASK_ID,
        operation_id="operation-agentic-draft-01",
        state_version=STATE_VERSION,
        confirmed_trip_facts=ConfirmedTripFacts(
            traveler_role="合成岗位A",
            destination="武汉",
            funding_type="其他经费",
            trip_start=date(2026, 10, 1),
            trip_end=date(2026, 10, 3),
            purpose="参加合成会议",
        ),
        policy_rule_ids=(*rail_rules, *hotel_rules, *meal_rules),
        included_items=(rail, hotel, meal),
        deferred_items=(
            AgenticDraftDeferredItem(
                work_item_id="ITEM-TAXI-01",
                disposition="deferred",
                resolution_reason="suspected_duplicate",
            ),
        ),
        adjustment_confirmations=(
            AgenticAdjustmentConfirmationRecord(
                request_id="adjustment-request-hotel-01",
                work_item_id="ITEM-HOTEL-01",
                calculation_id=hotel.calculation_result.calculation_id,
                adjustment_amount_fen=28_000,
                confirmed=True,
                confirmed_state_version=9,
            ),
        ),
        total_confirmable_amount_fen=171_000,
        total_adjustment_amount_fen=28_000,
    )


def test_package_draft_contract_represents_expected_business_result() -> None:
    request = _valid_request()

    assert [item.work_item_id for item in request.included_items] == [
        "ITEM-RAIL-01",
        "ITEM-HOTEL-01",
        "ITEM-MEAL-01",
    ]
    assert request.deferred_items[0].work_item_id == "ITEM-TAXI-01"
    assert request.total_confirmable_amount_fen == 171_000
    assert request.total_adjustment_amount_fen == 28_000


def test_package_totals_must_equal_included_calculation_results() -> None:
    payload = _valid_request().model_dump()
    payload["total_confirmable_amount_fen"] = 999_999

    with pytest.raises(ValidationError, match="可确认总额与工作项不一致"):
        AgenticDraftCreateRequest.model_validate(payload)


def test_included_and_deferred_work_items_must_be_disjoint() -> None:
    payload = _valid_request().model_dump()
    payload["deferred_items"] = (*payload["deferred_items"],
        {
            "work_item_id": "ITEM-RAIL-01",
            "disposition": "deferred",
            "resolution_reason": "user_preference",
        },
    )

    with pytest.raises(ValidationError, match="同时纳入草稿和暂缓"):
        AgenticDraftCreateRequest.model_validate(payload)


def test_adjusted_item_requires_confirmation_for_exact_calculation() -> None:
    missing = _valid_request().model_dump()
    missing["adjustment_confirmations"] = []

    with pytest.raises(ValidationError, match="必须先取得确认"):
        AgenticDraftCreateRequest.model_validate(missing)

    mismatched = _valid_request().model_dump()
    mismatched["adjustment_confirmations"][0][
        "adjustment_amount_fen"
    ] = 27_999
    with pytest.raises(ValidationError, match="计算结果不一致"):
        AgenticDraftCreateRequest.model_validate(mismatched)


def test_package_must_preserve_every_upstream_rule_id() -> None:
    payload = _valid_request().model_dump()
    payload["policy_rule_ids"] = payload["policy_rule_ids"][:-1]

    with pytest.raises(ValidationError, match="完整记录上游"):
        AgenticDraftCreateRequest.model_validate(payload)


def test_package_request_rejects_formal_submission_fields() -> None:
    payload = _valid_request().model_dump()
    payload["submit"] = True

    with pytest.raises(ValidationError, match="Extra inputs"):
        AgenticDraftCreateRequest.model_validate(payload)


def test_package_receipt_is_draft_only_and_requires_timezone() -> None:
    valid = AgenticDraftReceipt(
        draft_id="draft-agentic-01",
        task_id=TASK_ID,
        operation_id="operation-agentic-draft-01",
        state_version=STATE_VERSION,
        included_work_item_ids=(
            "ITEM-RAIL-01",
            "ITEM-HOTEL-01",
            "ITEM-MEAL-01",
        ),
        deferred_work_item_ids=("ITEM-TAXI-01",),
        total_confirmable_amount_fen=171_000,
        total_adjustment_amount_fen=28_000,
        payload_hash="a" * 64,
        created_at=datetime(2026, 10, 22, 10, 0, tzinfo=timezone.utc),
    )
    assert valid.status == "draft_created"
    assert not hasattr(valid, "submitted_at")

    payload = valid.model_dump()
    payload["created_at"] = datetime(2026, 10, 22, 10, 0)
    with pytest.raises(ValidationError, match="必须包含时区"):
        AgenticDraftReceipt.model_validate(payload)


def test_in_memory_store_creates_expected_simulated_package_draft() -> None:
    store = InMemoryAgenticPrecheckDraftStore(clock=lambda: FIXED_NOW)

    receipt = store.create_draft(_valid_request())

    assert receipt.status == "draft_created"
    assert receipt.included_work_item_ids == (
        "ITEM-RAIL-01",
        "ITEM-HOTEL-01",
        "ITEM-MEAL-01",
    )
    assert receipt.deferred_work_item_ids == ("ITEM-TAXI-01",)
    assert receipt.total_confirmable_amount_fen == 171_000
    assert receipt.total_adjustment_amount_fen == 28_000
    assert receipt.created_at == FIXED_NOW
    assert store.draft_count == 1


def test_same_operation_and_payload_return_same_package_receipt() -> None:
    store = InMemoryAgenticPrecheckDraftStore(clock=lambda: FIXED_NOW)
    request = _valid_request()

    first = store.create_draft(request)
    second = store.create_draft(request)

    assert second == first
    assert store.draft_count == 1


def test_same_operation_with_changed_payload_is_rejected() -> None:
    store = InMemoryAgenticPrecheckDraftStore(clock=lambda: FIXED_NOW)
    request = _valid_request()
    store.create_draft(request)
    changed_payload = request.model_dump()
    changed_payload["state_version"] += 1
    changed = AgenticDraftCreateRequest.model_validate(changed_payload)

    with pytest.raises(
        AgenticDraftOperationConflict,
        match="不同包级草稿内容",
    ):
        store.create_draft(changed)

    assert store.draft_count == 1


def test_package_store_exposes_no_formal_finance_actions() -> None:
    store = InMemoryAgenticPrecheckDraftStore(clock=lambda: FIXED_NOW)

    assert not hasattr(store, "submit")
    assert not hasattr(store, "approve")
    assert not hasattr(store, "pay")


def test_timeout_after_commit_is_recovered_by_operation_status() -> None:
    store = InMemoryAgenticPrecheckDraftStore(clock=lambda: FIXED_NOW)
    request = _valid_request()

    with pytest.raises(AgenticDraftResponseTimeout) as captured:
        store.create_draft(request, simulate_response_timeout=True)

    assert captured.value.operation_id == request.operation_id
    assert store.draft_count == 1
    status = store.get_operation_status(
        AgenticDraftOperationStatusRequest(
            operation_id=request.operation_id
        )
    )
    assert status.status == "completed"
    assert status.receipt is not None
    assert status.receipt.operation_id == request.operation_id
    assert status.checked_at == FIXED_NOW

    retried = store.create_draft(request)
    assert retried == status.receipt
    assert store.draft_count == 1


def test_unknown_operation_status_returns_no_receipt() -> None:
    store = InMemoryAgenticPrecheckDraftStore(clock=lambda: FIXED_NOW)

    status = store.get_operation_status(
        AgenticDraftOperationStatusRequest(
            operation_id="operation-agentic-unknown"
        )
    )

    assert status.status == "unknown"
    assert status.receipt is None
    assert store.draft_count == 0


def test_changed_payload_remains_conflict_after_timed_out_response() -> None:
    store = InMemoryAgenticPrecheckDraftStore(clock=lambda: FIXED_NOW)
    request = _valid_request()
    with pytest.raises(AgenticDraftResponseTimeout):
        store.create_draft(request, simulate_response_timeout=True)
    changed_payload = request.model_dump()
    changed_payload["state_version"] += 1
    changed = AgenticDraftCreateRequest.model_validate(changed_payload)

    with pytest.raises(AgenticDraftOperationConflict):
        store.create_draft(changed)

    assert store.draft_count == 1
