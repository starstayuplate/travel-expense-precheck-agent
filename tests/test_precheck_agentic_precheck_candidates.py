from app.models.agentic_precheck_action import CandidateSelection
from app.models.agentic_precheck_state import (
    AgenticPrecheckState,
    AgenticTaskPreferences,
    PrecheckWorkItemState,
)
from app.models.material_check import (
    MaterialCheckResult,
    MaterialRequirementCheck,
    VerifiedMaterialRule,
)
from app.models.policy_lookup import PolicyLookupResult
from app.models.rag_tool import Citation
from app.models.reimbursement_calculation import (
    ReimbursementCalculationResult,
    ReimbursementLineResult,
    VerifiedNumericRule,
)
from app.services.agentic_precheck_candidates import (
    enumerate_agentic_precheck_candidates,
)
from app.services.agentic_precheck_guard import (
    guard_agentic_precheck_selection,
)


TASK_ID = "PRECHECK-AGENT-01"
CITATION = Citation(
    evidence_rank=1,
    document_id="policy-agentic",
    source_filename="policy-agentic.md",
    page_number=1,
    chunk_id="chunk-agentic",
    snippet="合成制度规则，仅用于PRECHECK-AGENT-01开发测试。",
)


def _policy(category: str) -> PolicyLookupResult:
    return PolicyLookupResult(
        task_id=TASK_ID,
        explanation_status="answered",
        execution_status="verified",
        material_rules=(
            VerifiedMaterialRule(
                rule_id=f"RULE-{category}-material",
                required_material_codes=("transport_ticket",),
                citation=CITATION,
            ),
        ),
        numeric_rules=(
            VerifiedNumericRule(
                rule_id=f"RULE-{category}-amount",
                category=category,
                limit_amount_fen=100_000,
                unit="per_item",
                citation=CITATION,
            ),
        ),
    )


def _complete_material(item_id: str, category: str) -> MaterialCheckResult:
    return MaterialCheckResult(
        check_id=f"check-{item_id.lower()}",
        task_id=TASK_ID,
        status="complete",
        requirements=(
            MaterialRequirementCheck(
                material_code="transport_ticket",
                status="present",
                source_rule_ids=(f"RULE-{category}-material",),
                source_citations=(CITATION,),
                provided_material_ids=(f"material-{item_id.lower()}",),
            ),
        ),
    )


def _calculation(
    item_id: str,
    category: str,
    material: MaterialCheckResult,
) -> ReimbursementCalculationResult:
    return ReimbursementCalculationResult(
        calculation_id=f"calculation-{item_id.lower()}",
        task_id=TASK_ID,
        material_check_id=material.check_id,
        lines=(
            ReimbursementLineResult(
                claim_id=f"claim-{item_id.lower()}",
                category=category,
                claimed_amount_fen=45_000,
                rule_id=f"RULE-{category}-amount",
                limit_amount_fen=100_000,
                unit="per_item",
                quantity=1,
                policy_cap_fen=100_000,
                confirmable_amount_fen=45_000,
                adjustment_amount_fen=0,
                citation=CITATION,
            ),
        ),
        total_claimed_amount_fen=45_000,
        total_confirmable_amount_fen=45_000,
        total_adjustment_amount_fen=0,
        adjustment_required=False,
    )


def _unstarted_items() -> tuple[PrecheckWorkItemState, ...]:
    return (
        PrecheckWorkItemState(
            work_item_id="ITEM-RAIL-01",
            expense_category="transport",
        ),
        PrecheckWorkItemState(
            work_item_id="ITEM-HOTEL-01",
            expense_category="lodging",
            pending_fact_fields=("designated_hotel_proof",),
        ),
        PrecheckWorkItemState(
            work_item_id="ITEM-MEAL-01",
            expense_category="meals",
            pending_fact_fields=("organizer_provided_meals",),
        ),
        PrecheckWorkItemState(
            work_item_id="ITEM-TAXI-01",
            expense_category="local_transport",
            risk_flags=("suspected_duplicate",),
        ),
    )


def _state_a() -> AgenticPrecheckState:
    return AgenticPrecheckState(
        task_id=TASK_ID,
        state_version=1,
        work_items=_unstarted_items(),
    )


def _state_b() -> AgenticPrecheckState:
    items = list(_unstarted_items())
    items[0] = items[0].model_copy(
        update={
            "policy_status": "verified",
            "policy_result": _policy("transport"),
            "last_changed_version": 2,
        }
    )
    return AgenticPrecheckState(
        task_id=TASK_ID,
        state_version=2,
        work_items=tuple(items),
    )


def _state_c() -> AgenticPrecheckState:
    items = list(_unstarted_items())
    rail_material = _complete_material("ITEM-RAIL-01", "transport")
    items[0] = items[0].model_copy(
        update={
            "policy_status": "verified",
            "policy_result": _policy("transport"),
            "material_status": "complete",
            "material_result": rail_material,
            "last_changed_version": 3,
        }
    )
    for index, category in ((1, "lodging"), (2, "meals")):
        items[index] = items[index].model_copy(
            update={
                "policy_status": "verified",
                "policy_result": _policy(category),
                "last_changed_version": 3,
            }
        )
    return AgenticPrecheckState(
        task_id=TASK_ID,
        state_version=3,
        work_items=tuple(items),
    )


def _action_types(state: AgenticPrecheckState) -> set[str]:
    snapshot = enumerate_agentic_precheck_candidates(state)
    return {candidate.action_type for candidate in snapshot.candidates}


def test_decision_point_a_exposes_multiple_initial_actions() -> None:
    snapshot = enumerate_agentic_precheck_candidates(_state_a())

    assert len(snapshot.candidates) == 7
    assert {candidate.action_type for candidate in snapshot.candidates} == {
        "lookup_policy",
        "request_user_input",
        "defer_work_item",
        "request_human_review",
    }
    request = next(
        item
        for item in snapshot.candidates
        if item.action_type == "request_user_input"
    )
    assert request.target_work_item_ids == (
        "ITEM-HOTEL-01",
        "ITEM-MEAL-01",
    )


def test_decision_point_b_mixes_check_lookup_defer_and_question() -> None:
    action_types = _action_types(_state_b())

    assert {
        "check_materials",
        "lookup_policy",
        "request_user_input",
        "defer_work_item",
        "request_human_review",
    }.issubset(action_types)


def test_decision_point_c_can_calculate_while_other_items_remain_open() -> None:
    snapshot = enumerate_agentic_precheck_candidates(_state_c())
    calculate = [
        candidate
        for candidate in snapshot.candidates
        if candidate.action_type == "calculate_reimbursement"
    ]

    assert len(calculate) == 1
    assert calculate[0].target_work_item_ids == ("ITEM-RAIL-01",)
    assert {
        "calculate_reimbursement",
        "check_materials",
        "lookup_policy",
        "request_user_input",
        "defer_work_item",
        "request_human_review",
    }.issubset(_action_types(_state_c()))


def test_candidate_ids_and_order_are_stable_for_same_snapshot() -> None:
    state = _state_a()
    reordered = state.model_copy(
        update={"work_items": tuple(reversed(state.work_items))}
    )

    first = enumerate_agentic_precheck_candidates(state)
    second = enumerate_agentic_precheck_candidates(reordered)

    assert first == second
    assert len({item.candidate_id for item in first.candidates}) == len(
        first.candidates
    )


def test_candidate_ids_change_with_state_version() -> None:
    state = _state_a()
    next_version = state.model_copy(update={"state_version": 2})

    first_ids = {
        item.candidate_id
        for item in enumerate_agentic_precheck_candidates(state).candidates
    }
    next_ids = {
        item.candidate_id
        for item in enumerate_agentic_precheck_candidates(
            next_version
        ).candidates
    }

    assert first_ids.isdisjoint(next_ids)


def test_create_draft_requires_every_item_to_be_resolved() -> None:
    material = _complete_material("ITEM-RAIL-01", "transport")
    calculation = _calculation("ITEM-RAIL-01", "transport", material)
    rail = PrecheckWorkItemState(
        work_item_id="ITEM-RAIL-01",
        expense_category="transport",
        policy_status="verified",
        policy_result=_policy("transport"),
        material_status="complete",
        material_result=material,
        calculation_status="completed",
        calculation_result=calculation,
        disposition="ready_for_draft",
    )
    taxi = PrecheckWorkItemState(
        work_item_id="ITEM-TAXI-01",
        expense_category="local_transport",
        risk_flags=("suspected_duplicate",),
        disposition="deferred",
        resolution_reason="suspected_duplicate",
    )
    resolved = AgenticPrecheckState(
        task_id=TASK_ID,
        work_items=(rail, taxi),
    )
    unresolved = resolved.model_copy(
        update={"work_items": (rail, _unstarted_items()[1])}
    )

    candidates = enumerate_agentic_precheck_candidates(resolved).candidates
    assert [item.action_type for item in candidates] == ["create_draft"]
    assert enumerate_agentic_precheck_candidates(
        unresolved
    ).candidates[-1].action_type != "create_draft"


def test_terminal_state_has_no_candidates() -> None:
    completed = AgenticPrecheckState(
        task_id=TASK_ID,
        status="completed",
        work_items=_unstarted_items(),
        business_outcome="no_eligible_items",
        stop_reason="completed",
    )

    snapshot = enumerate_agentic_precheck_candidates(completed)
    assert snapshot.candidates == ()


def test_defer_candidate_respects_task_preference_but_human_review_remains() -> None:
    state = _state_a().model_copy(
        update={
            "preferences": AgenticTaskPreferences(
                allow_defer_nonblocking_items=False
            )
        }
    )

    taxi_actions = {
        candidate.action_type
        for candidate in enumerate_agentic_precheck_candidates(
            state
        ).candidates
        if candidate.target_work_item_ids == ("ITEM-TAXI-01",)
    }

    assert "defer_work_item" not in taxi_actions
    assert "request_human_review" in taxi_actions


def test_guard_accepts_only_a_current_enumerated_candidate() -> None:
    state = _state_a()
    snapshot = enumerate_agentic_precheck_candidates(state)
    candidate = next(
        item
        for item in snapshot.candidates
        if item.action_type == "lookup_policy"
        and item.target_work_item_ids == ("ITEM-RAIL-01",)
    )
    selection = CandidateSelection(
        candidate_id=candidate.candidate_id,
        observed_state_version=state.state_version,
        reason_code="advance_unblocked_items",
    )

    decision = guard_agentic_precheck_selection(state, selection)

    assert decision.allowed is True
    assert decision.candidate == candidate


def test_guard_rejects_stale_unknown_and_invalid_reason() -> None:
    state = _state_b()
    snapshot = enumerate_agentic_precheck_candidates(state)
    rail_check = next(
        item
        for item in snapshot.candidates
        if item.action_type == "check_materials"
    )

    stale = guard_agentic_precheck_selection(
        state,
        CandidateSelection(
            candidate_id=rail_check.candidate_id,
            observed_state_version=1,
            reason_code="advance_unblocked_items",
        ),
    )
    unknown = guard_agentic_precheck_selection(
        state,
        CandidateSelection(
            candidate_id="cand-does-not-exist",
            observed_state_version=2,
            reason_code="advance_unblocked_items",
        ),
    )
    invalid_reason = guard_agentic_precheck_selection(
        state,
        CandidateSelection(
            candidate_id=rail_check.candidate_id,
            observed_state_version=2,
            reason_code="isolate_risky_item",
        ),
    )

    assert stale.error == "stale_state"
    assert unknown.error == "unknown_candidate"
    assert invalid_reason.error == "invalid_reason"
