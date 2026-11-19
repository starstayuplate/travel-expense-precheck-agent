import pytest
from pydantic import ValidationError

from app.models.agentic_precheck_action import (
    CandidateActionSet,
    CandidateSelection,
    PrecheckCandidateAction,
)
from app.models.agentic_precheck_state import (
    AgenticPrecheckState,
    PendingFactRequestItem,
    PendingUserFactRequest,
    PrecheckWorkItemState,
)


TASK_ID = "PRECHECK-AGENT-01"


def _work_items() -> tuple[PrecheckWorkItemState, ...]:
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


def _candidate(
    candidate_id: str,
    action_type: str,
    targets: tuple[str, ...],
    prerequisite: str,
    reason: str,
) -> PrecheckCandidateAction:
    return PrecheckCandidateAction(
        candidate_id=candidate_id,
        task_id=TASK_ID,
        state_version=1,
        action_type=action_type,
        target_work_item_ids=targets,
        prerequisite_codes=(prerequisite,),
        allowed_reason_codes=(reason,),
    )


def test_initial_state_holds_four_independent_work_items() -> None:
    state = AgenticPrecheckState(
        task_id=TASK_ID,
        work_items=_work_items(),
    )

    assert state.status == "active"
    assert len(state.work_items) == 4
    assert state.work_items[1].pending_fact_fields == (
        "designated_hotel_proof",
    )
    assert state.work_items[3].risk_flags == ("suspected_duplicate",)


def test_duplicate_work_item_ids_are_rejected() -> None:
    duplicate = _work_items()[0].model_copy()

    with pytest.raises(ValidationError, match="工作项ID不能重复"):
        AgenticPrecheckState(
            task_id=TASK_ID,
            work_items=(_work_items()[0], duplicate),
        )


def test_unverified_policy_cannot_skip_to_material_or_calculation() -> None:
    with pytest.raises(ValidationError, match="不能检查或计算"):
        PrecheckWorkItemState(
            work_item_id="ITEM-RAIL-01",
            expense_category="transport",
            material_status="complete",
        )

    with pytest.raises(ValidationError, match="制度状态必须有对应制度结果"):
        PrecheckWorkItemState(
            work_item_id="ITEM-RAIL-01",
            expense_category="transport",
            policy_status="verified",
            calculation_status="completed",
        )


def test_draftable_item_requires_completed_safe_prerequisites() -> None:
    with pytest.raises(ValidationError, match="必须完成材料和金额步骤"):
        PrecheckWorkItemState(
            work_item_id="ITEM-RAIL-01",
            expense_category="transport",
            disposition="ready_for_draft",
        )

    with pytest.raises(ValidationError, match="风险标记"):
        PrecheckWorkItemState(
            work_item_id="ITEM-TAXI-01",
            expense_category="local_transport",
            risk_flags=("suspected_duplicate",),
            disposition="ready_for_draft",
        )


def test_deferred_item_requires_structured_reason() -> None:
    with pytest.raises(ValidationError, match="必须且只能包含处置原因"):
        PrecheckWorkItemState(
            work_item_id="ITEM-TAXI-01",
            expense_category="local_transport",
            disposition="deferred",
        )

    deferred = PrecheckWorkItemState(
        work_item_id="ITEM-TAXI-01",
        expense_category="local_transport",
        risk_flags=("suspected_duplicate",),
        disposition="deferred",
        resolution_reason="suspected_duplicate",
    )
    assert deferred.resolution_reason == "suspected_duplicate"


def test_one_user_request_can_bundle_facts_from_two_work_items() -> None:
    request = PendingUserFactRequest(
        request_id="request-facts-01",
        created_state_version=1,
        items=(
            PendingFactRequestItem(
                work_item_id="ITEM-HOTEL-01",
                field="designated_hotel_proof",
            ),
            PendingFactRequestItem(
                work_item_id="ITEM-MEAL-01",
                field="organizer_provided_meals",
            ),
        ),
    )
    state = AgenticPrecheckState(
        task_id=TASK_ID,
        status="awaiting_user_input",
        work_items=_work_items(),
        pending_user_request=request,
        stop_reason="awaiting_user_input",
    )

    assert len(state.pending_user_request.items) == 2


def test_user_request_must_reference_declared_pending_fact() -> None:
    request = PendingUserFactRequest(
        request_id="request-invalid",
        created_state_version=1,
        items=(
            PendingFactRequestItem(
                work_item_id="ITEM-RAIL-01",
                field="organizer_provided_meals",
            ),
        ),
    )

    with pytest.raises(ValidationError, match="不属于工作项待补充事实"):
        AgenticPrecheckState(
            task_id=TASK_ID,
            status="awaiting_user_input",
            work_items=_work_items(),
            pending_user_request=request,
            stop_reason="awaiting_user_input",
        )


def test_candidate_snapshot_can_expose_multiple_legal_action_types() -> None:
    candidates = CandidateActionSet(
        task_id=TASK_ID,
        state_version=1,
        candidates=(
            _candidate(
                "cand-policy-rail",
                "lookup_policy",
                ("ITEM-RAIL-01",),
                "policy_not_started",
                "advance_unblocked_items",
            ),
            _candidate(
                "cand-policy-hotel",
                "lookup_policy",
                ("ITEM-HOTEL-01",),
                "policy_not_started",
                "resolve_high_impact_uncertainty",
            ),
            _candidate(
                "cand-request-combined-facts",
                "request_user_input",
                ("ITEM-HOTEL-01", "ITEM-MEAL-01"),
                "missing_user_facts_available",
                "minimize_user_interruptions",
            ),
            _candidate(
                "cand-defer-taxi",
                "defer_work_item",
                ("ITEM-TAXI-01",),
                "risk_flag_present",
                "isolate_risky_item",
            ),
        ),
    )

    assert len(candidates.candidates) == 4
    assert {item.action_type for item in candidates.candidates} == {
        "lookup_policy",
        "request_user_input",
        "defer_work_item",
    }


def test_candidate_snapshot_rejects_stale_or_duplicate_entries() -> None:
    valid = _candidate(
        "cand-policy-rail",
        "lookup_policy",
        ("ITEM-RAIL-01",),
        "policy_not_started",
        "advance_unblocked_items",
    )
    stale = valid.model_copy(
        update={"candidate_id": "cand-policy-hotel", "state_version": 2}
    )

    with pytest.raises(ValidationError, match="同一任务状态快照"):
        CandidateActionSet(
            task_id=TASK_ID,
            state_version=1,
            candidates=(valid, stale),
        )

    with pytest.raises(ValidationError, match="ID不能重复"):
        CandidateActionSet(
            task_id=TASK_ID,
            state_version=1,
            candidates=(valid, valid),
        )


def test_agent_selection_cannot_supply_business_arguments() -> None:
    selection = CandidateSelection(
        candidate_id="cand-policy-rail",
        observed_state_version=1,
        reason_code="advance_unblocked_items",
    )
    assert set(selection.model_dump()) == {
        "candidate_id",
        "observed_state_version",
        "reason_code",
    }

    with pytest.raises(ValidationError, match="Extra inputs"):
        CandidateSelection.model_validate(
            {
                "candidate_id": "cand-policy-rail",
                "observed_state_version": 1,
                "reason_code": "advance_unblocked_items",
                "arguments": {"amount_fen": 999_999_00},
            }
        )
