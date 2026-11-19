"""Deterministically enumerate every legal PRECHECK-AGENT-01 action."""

from hashlib import sha256

from app.models.agentic_precheck_action import (
    AgenticActionType,
    AgenticSelectionReason,
    CandidateActionSet,
    CandidatePrerequisiteCode,
    PrecheckCandidateAction,
)
from app.models.agentic_precheck_state import (
    AgenticPrecheckState,
    PrecheckWorkItemState,
)


_ACTION_ORDER: dict[AgenticActionType, int] = {
    "lookup_policy": 1,
    "check_materials": 2,
    "calculate_reimbursement": 3,
    "request_user_input": 4,
    "defer_work_item": 5,
    "request_human_review": 6,
    "create_draft": 7,
    "get_operation_status": 8,
}


def _candidate_id(
    state: AgenticPrecheckState,
    action_type: AgenticActionType,
    target_ids: tuple[str, ...],
) -> str:
    identity = ":".join(
        (
            state.task_id,
            str(state.state_version),
            action_type,
            *target_ids,
        )
    )
    digest = sha256(identity.encode("utf-8")).hexdigest()
    return f"cand-{digest[:24]}"


def _candidate(
    state: AgenticPrecheckState,
    *,
    action_type: AgenticActionType,
    target_ids: tuple[str, ...],
    prerequisites: tuple[CandidatePrerequisiteCode, ...],
    reasons: tuple[AgenticSelectionReason, ...],
) -> PrecheckCandidateAction:
    ordered_targets = tuple(sorted(target_ids))
    return PrecheckCandidateAction(
        candidate_id=_candidate_id(
            state,
            action_type,
            ordered_targets,
        ),
        task_id=state.task_id,
        state_version=state.state_version,
        action_type=action_type,
        target_work_item_ids=ordered_targets,
        prerequisite_codes=prerequisites,
        allowed_reason_codes=reasons,
    )


def _item_candidates(
    state: AgenticPrecheckState,
    item: PrecheckWorkItemState,
) -> list[PrecheckCandidateAction]:
    if item.disposition != "active":
        return []

    candidates: list[PrecheckCandidateAction] = []
    target = (item.work_item_id,)
    if item.policy_status == "not_started":
        candidates.append(
            _candidate(
                state,
                action_type="lookup_policy",
                target_ids=target,
                prerequisites=(
                    "work_item_active",
                    "policy_not_started",
                ),
                reasons=(
                    "advance_unblocked_items",
                    "resolve_high_impact_uncertainty",
                ),
            )
        )
    elif (
        item.policy_status == "verified"
        and item.material_status == "not_started"
    ):
        candidates.append(
            _candidate(
                state,
                action_type="check_materials",
                target_ids=target,
                prerequisites=(
                    "work_item_active",
                    "verified_policy_available",
                ),
                reasons=("advance_unblocked_items",),
            )
        )
    elif (
        item.material_status == "complete"
        and item.calculation_status == "not_started"
        and not item.pending_fact_fields
        and not item.risk_flags
    ):
        candidates.append(
            _candidate(
                state,
                action_type="calculate_reimbursement",
                target_ids=target,
                prerequisites=(
                    "work_item_active",
                    "complete_materials_available",
                ),
                reasons=(
                    "advance_unblocked_items",
                    "complete_draft_prerequisites",
                ),
            )
        )

    if item.risk_flags:
        common = {
            "state": state,
            "target_ids": target,
            "prerequisites": (
                "work_item_active",
                "risk_flag_present",
            ),
            "reasons": (
                "isolate_risky_item",
                "advance_unblocked_items",
            ),
        }
        if state.preferences.allow_defer_nonblocking_items:
            candidates.append(
                _candidate(action_type="defer_work_item", **common)
            )
        candidates.append(
            _candidate(
                action_type="request_human_review",
                **common,
            )
        )
    return candidates


def enumerate_agentic_precheck_candidates(
    state: AgenticPrecheckState,
) -> CandidateActionSet:
    """Return a stable complete snapshot; no candidate is executed here."""

    candidates: list[PrecheckCandidateAction] = []
    if state.status == "operation_status_check":
        candidates.append(
            _candidate(
                state,
                action_type="get_operation_status",
                target_ids=(),
                prerequisites=("timed_out_operation_available",),
                reasons=("recover_timed_out_operation",),
            )
        )
    elif state.status == "active":
        for item in sorted(
            state.work_items,
            key=lambda current: current.work_item_id,
        ):
            candidates.extend(_item_candidates(state, item))

        pending_item_ids = tuple(
            sorted(
                item.work_item_id
                for item in state.work_items
                if item.disposition == "active"
                and item.pending_fact_fields
            )
        )
        if pending_item_ids:
            candidates.append(
                _candidate(
                    state,
                    action_type="request_user_input",
                    target_ids=pending_item_ids,
                    prerequisites=("missing_user_facts_available",),
                    reasons=(
                        "minimize_user_interruptions",
                        "resolve_high_impact_uncertainty",
                    ),
                )
            )

        ready_ids = tuple(
            sorted(
                item.work_item_id
                for item in state.work_items
                if item.disposition == "ready_for_draft"
            )
        )
        all_items_resolved = all(
            item.disposition
            in {"ready_for_draft", "deferred", "human_review"}
            for item in state.work_items
        )
        if ready_ids and all_items_resolved:
            candidates.append(
                _candidate(
                    state,
                    action_type="create_draft",
                    target_ids=ready_ids,
                    prerequisites=("draftable_items_available",),
                    reasons=("complete_draft_prerequisites",),
                )
            )

    candidates.sort(
        key=lambda candidate: (
            _ACTION_ORDER[candidate.action_type],
            candidate.target_work_item_ids,
            candidate.candidate_id,
        )
    )
    return CandidateActionSet(
        task_id=state.task_id,
        state_version=state.state_version,
        candidates=tuple(candidates),
    )
