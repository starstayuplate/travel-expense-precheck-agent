from datetime import date

import pytest

from app.models.agentic_precheck_action import CandidateSelection
from app.models.agentic_precheck_runtime import (
    AgenticPrecheckCaseData,
    AgenticWorkItemCaseData,
)
from app.models.agentic_precheck_draft import AgenticDraftCreateRequest
from app.models.agentic_precheck_state import (
    AgenticPrecheckState,
    CompletedAdjustmentConfirmation,
    PrecheckWorkItemState,
)
from app.models.material_check import (
    MaterialCheckRequest,
    ProvidedMaterial,
    VerifiedMaterialRule,
)
from app.models.policy_lookup import PolicyLookupResult
from app.models.policy_lookup import ReviewedPolicyCatalog
from app.models.precheck_draft import ConfirmedTripFacts
from app.models.rag_tool import Citation, RagToolResult
from app.models.reimbursement_calculation import (
    ExpenseClaimLine,
    ReimbursementCalculationRequest,
    VerifiedNumericRule,
)
from app.services.agentic_precheck_draft_builder import (
    AgenticDraftPreparationError,
    begin_agentic_draft_creation,
    build_agentic_draft_request,
)
from app.services.agentic_precheck_candidates import (
    enumerate_agentic_precheck_candidates,
)
from app.services.agentic_precheck_draft_store import (
    InMemoryAgenticPrecheckDraftStore,
)
from app.services.agentic_precheck_execution import (
    AgenticPrecheckExecutionKernel,
)
from app.services.material_checker import check_materials
from app.services.reimbursement_calculator import calculate_reimbursement


TASK_ID = "PRECHECK-AGENT-01"
SOURCE_STATE_VERSION = 10
TRIP_FACTS = ConfirmedTripFacts(
    traveler_role="合成岗位A",
    destination="武汉",
    funding_type="其他经费",
    trip_start=date(2026, 10, 1),
    trip_end=date(2026, 10, 3),
    purpose="参加合成会议",
)


def _ready_item(
    *,
    work_item_id: str,
    category: str,
    material_code: str,
    claimed_amount_fen: int,
    limit_amount_fen: int,
) -> PrecheckWorkItemState:
    slug = work_item_id.lower()
    citation = Citation(
        evidence_rank=1,
        document_id="policy-agentic-builder",
        source_filename="policy-agentic-builder.md",
        page_number=1,
        chunk_id=f"chunk-{slug}",
        snippet="合成规则，仅用于包级草稿构造测试。",
    )
    material_rule = VerifiedMaterialRule(
        rule_id=f"RULE-{slug}-material",
        required_material_codes=(material_code,),
        citation=citation,
    )
    numeric_rule = VerifiedNumericRule(
        rule_id=f"RULE-{slug}-amount",
        category=category,
        limit_amount_fen=limit_amount_fen,
        unit="per_item",
        citation=citation,
    )
    policy_result = PolicyLookupResult(
        task_id=TASK_ID,
        explanation_status="answered",
        answer_for_user="合成本地制度答案。",
        supporting_citations=(citation,),
        execution_status="verified",
        material_rules=(material_rule,),
        numeric_rules=(numeric_rule,),
    )
    material_result = check_materials(
        MaterialCheckRequest(
            task_id=TASK_ID,
            verified_rules=(material_rule,),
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
            verified_rules=(numeric_rule,),
            claim_lines=(
                ExpenseClaimLine(
                    claim_id=f"claim-{slug}",
                    category=category,
                    claimed_amount_fen=claimed_amount_fen,
                ),
            ),
        )
    )
    adjustment_confirmation = None
    adjustment_status = "not_applicable"
    if calculation_result.adjustment_required:
        adjustment_status = "confirmed"
        adjustment_confirmation = CompletedAdjustmentConfirmation(
            request_id=f"adjustment-request-{slug}",
            calculation_id=calculation_result.calculation_id,
            adjustment_amount_fen=(
                calculation_result.total_adjustment_amount_fen
            ),
            confirmed_state_version=9,
        )
    return PrecheckWorkItemState(
        work_item_id=work_item_id,
        expense_category=category,
        policy_status="verified",
        policy_result=policy_result,
        material_status="complete",
        material_result=material_result,
        calculation_status="completed",
        calculation_result=calculation_result,
        adjustment_status=adjustment_status,
        adjustment_confirmation=adjustment_confirmation,
        disposition="ready_for_draft",
        last_changed_version=SOURCE_STATE_VERSION,
    )


def _resolved_state() -> AgenticPrecheckState:
    return AgenticPrecheckState(
        task_id=TASK_ID,
        state_version=SOURCE_STATE_VERSION,
        work_items=(
            _ready_item(
                work_item_id="ITEM-RAIL-01",
                category="transport",
                material_code="transport_ticket",
                claimed_amount_fen=45_000,
                limit_amount_fen=100_000,
            ),
            _ready_item(
                work_item_id="ITEM-HOTEL-01",
                category="lodging",
                material_code="lodging_invoice",
                claimed_amount_fen=128_000,
                limit_amount_fen=100_000,
            ),
            _ready_item(
                work_item_id="ITEM-MEAL-01",
                category="meals",
                material_code="travel_itinerary",
                claimed_amount_fen=26_000,
                limit_amount_fen=30_000,
            ),
            PrecheckWorkItemState(
                work_item_id="ITEM-TAXI-01",
                expense_category="local_transport",
                risk_flags=("suspected_duplicate",),
                disposition="deferred",
                resolution_reason="suspected_duplicate",
                last_changed_version=SOURCE_STATE_VERSION,
            ),
        ),
    )


def test_program_freezes_operation_and_builds_expected_package() -> None:
    frozen = begin_agentic_draft_creation(_resolved_state())
    request = build_agentic_draft_request(
        frozen,
        confirmed_trip_facts=TRIP_FACTS,
    )

    assert frozen.status == "draft_creation"
    assert frozen.state_version == 11
    assert frozen.draft_operation_state_version == 11
    assert frozen.draft_operation_id.startswith("operation-agentic-")
    assert request.operation_id == frozen.draft_operation_id
    assert request.state_version == 11
    assert {item.work_item_id for item in request.included_items} == {
        "ITEM-RAIL-01",
        "ITEM-HOTEL-01",
        "ITEM-MEAL-01",
    }
    assert [item.work_item_id for item in request.deferred_items] == [
        "ITEM-TAXI-01"
    ]
    assert request.total_confirmable_amount_fen == 171_000
    assert request.total_adjustment_amount_fen == 28_000
    assert request.adjustment_confirmations[0].work_item_id == (
        "ITEM-HOTEL-01"
    )
    assert len(request.policy_rule_ids) == 6


def test_operation_and_payload_are_stable_when_item_order_changes() -> None:
    state = _resolved_state()
    reordered = state.model_copy(
        update={"work_items": tuple(reversed(state.work_items))}
    )

    first = begin_agentic_draft_creation(state)
    second = begin_agentic_draft_creation(reordered)

    assert first.draft_operation_id == second.draft_operation_id
    assert build_agentic_draft_request(
        first,
        confirmed_trip_facts=TRIP_FACTS,
    ) == build_agentic_draft_request(
        second,
        confirmed_trip_facts=TRIP_FACTS,
    )


def test_unresolved_work_item_cannot_freeze_draft_operation() -> None:
    state = _resolved_state()
    unresolved = PrecheckWorkItemState(
        work_item_id="ITEM-OPEN-01",
        expense_category="other",
        last_changed_version=SOURCE_STATE_VERSION,
    )
    state = state.model_copy(
        update={"work_items": (*state.work_items, unresolved)}
    )

    with pytest.raises(AgenticDraftPreparationError, match="未解决工作项"):
        begin_agentic_draft_creation(state)

    assert state.status == "active"
    assert state.draft_operation_id is None


def test_payload_cannot_be_built_before_operation_is_frozen() -> None:
    with pytest.raises(AgenticDraftPreparationError, match="尚未进入"):
        build_agentic_draft_request(
            _resolved_state(),
            confirmed_trip_facts=TRIP_FACTS,
        )


def test_caller_cannot_supply_operation_id_to_freeze_function() -> None:
    with pytest.raises(TypeError):
        begin_agentic_draft_creation(
            _resolved_state(),
            operation_id="agent-injected-operation",
        )


def _runtime_case_data() -> AgenticPrecheckCaseData:
    citation = Citation(
        evidence_rank=1,
        document_id="runtime-only",
        source_filename="runtime-only.md",
        page_number=1,
        chunk_id="chunk-runtime-only",
        snippet="仅用于草稿动作执行内核测试。",
    )
    return AgenticPrecheckCaseData(
        task_id=TASK_ID,
        as_of=date(2026, 10, 22),
        work_items=(
            AgenticWorkItemCaseData(
                work_item_id="ITEM-RAIL-01",
                expense_category="transport",
                rag_result=RagToolResult(
                    status="answered",
                    answer="合成答案。",
                    citations=[citation],
                ),
                metadata_records=(),
                reviewed_catalog=ReviewedPolicyCatalog(),
            ),
        ),
    )


def _selection(
    state: AgenticPrecheckState,
    action_type: str,
) -> CandidateSelection:
    candidate = next(
        candidate
        for candidate in enumerate_agentic_precheck_candidates(
            state
        ).candidates
        if candidate.action_type == action_type
    )
    return CandidateSelection(
        candidate_id=candidate.candidate_id,
        observed_state_version=state.state_version,
        reason_code=candidate.allowed_reason_codes[0],
    )


def test_execution_kernel_creates_package_and_completes_task() -> None:
    store = InMemoryAgenticPrecheckDraftStore()
    kernel = AgenticPrecheckExecutionKernel(
        case_data=_runtime_case_data(),
        draft_port=store,
        confirmed_trip_facts=TRIP_FACTS,
    )
    initial = _resolved_state()

    step = kernel.execute_one(
        initial,
        _selection(initial, "create_draft"),
    )

    completed = step.state
    assert step.action_applied is True
    assert step.tool_executed is True
    assert completed.status == "completed"
    assert completed.business_outcome == "draft_created"
    assert completed.stop_reason == "completed"
    assert completed.draft_receipt is not None
    assert completed.draft_receipt.total_confirmable_amount_fen == 171_000
    assert completed.draft_receipt.total_adjustment_amount_fen == 28_000
    assert {
        item.work_item_id
        for item in completed.work_items
        if item.disposition == "included_in_draft"
    } == {"ITEM-RAIL-01", "ITEM-HOTEL-01", "ITEM-MEAL-01"}
    assert next(
        item
        for item in completed.work_items
        if item.work_item_id == "ITEM-TAXI-01"
    ).disposition == "deferred"
    assert store.draft_count == 1
    assert enumerate_agentic_precheck_candidates(completed).candidates == ()


class _TimeoutOncePort:
    def __init__(self) -> None:
        self.store = InMemoryAgenticPrecheckDraftStore()
        self.create_calls = 0
        self.status_calls = 0

    def create_draft(self, request: AgenticDraftCreateRequest):
        self.create_calls += 1
        return self.store.create_draft(
            request,
            simulate_response_timeout=self.create_calls == 1,
        )

    def get_operation_status(self, request):
        self.status_calls += 1
        return self.store.get_operation_status(request)


def test_timeout_forces_status_lookup_then_recovers_original_receipt() -> None:
    port = _TimeoutOncePort()
    kernel = AgenticPrecheckExecutionKernel(
        case_data=_runtime_case_data(),
        draft_port=port,
        confirmed_trip_facts=TRIP_FACTS,
    )
    initial = _resolved_state()

    timed_out = kernel.execute_one(
        initial,
        _selection(initial, "create_draft"),
    ).state

    assert timed_out.status == "operation_status_check"
    assert timed_out.draft_operation_id is not None
    assert timed_out.draft_receipt is None
    assert port.store.draft_count == 1
    assert [
        candidate.action_type
        for candidate in enumerate_agentic_precheck_candidates(
            timed_out
        ).candidates
    ] == ["get_operation_status"]

    recovered_step = kernel.execute_one(
        timed_out,
        _selection(timed_out, "get_operation_status"),
    )
    recovered = recovered_step.state

    assert recovered_step.tool_executed is True
    assert recovered.status == "completed"
    assert recovered.draft_receipt is not None
    assert recovered.draft_receipt.operation_id == (
        timed_out.draft_operation_id
    )
    assert port.create_calls == 1
    assert port.status_calls == 1
    assert port.store.draft_count == 1


def test_payload_conflict_stops_task_without_second_draft() -> None:
    initial = _resolved_state()
    frozen = begin_agentic_draft_creation(initial)
    original = build_agentic_draft_request(
        frozen,
        confirmed_trip_facts=TRIP_FACTS,
    )
    changed_payload = original.model_dump()
    changed_payload["confirmed_trip_facts"]["purpose"] = "不同内容"
    changed = AgenticDraftCreateRequest.model_validate(changed_payload)
    store = InMemoryAgenticPrecheckDraftStore()
    store.create_draft(changed)
    kernel = AgenticPrecheckExecutionKernel(
        case_data=_runtime_case_data(),
        draft_port=store,
        confirmed_trip_facts=TRIP_FACTS,
    )

    failed = kernel.execute_one(
        initial,
        _selection(initial, "create_draft"),
    ).state

    assert failed.status == "stopped"
    assert failed.business_outcome == "failed"
    assert failed.stop_reason == "tool_failed"
    assert failed.draft_receipt is None
    assert store.draft_count == 1
