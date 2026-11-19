"""Freeze and build a deterministic package draft payload from task state."""

from hashlib import sha256
import json

from app.models.agentic_precheck_draft import (
    AgenticAdjustmentConfirmationRecord,
    AgenticDraftCreateRequest,
    AgenticDraftDeferredItem,
    AgenticDraftIncludedItem,
)
from app.models.agentic_precheck_state import AgenticPrecheckState
from app.models.precheck_draft import ConfirmedTripFacts


class AgenticDraftPreparationError(ValueError):
    """The task state cannot safely produce a package draft payload."""


def _draft_operation_id(state: AgenticPrecheckState) -> str:
    included = []
    resolved = []
    for item in sorted(state.work_items, key=lambda current: current.work_item_id):
        if item.disposition == "ready_for_draft":
            if item.calculation_result is None:
                raise AgenticDraftPreparationError(
                    "可入草稿工作项缺少金额计算结果"
                )
            included.append(
                {
                    "work_item_id": item.work_item_id,
                    "calculation_id": item.calculation_result.calculation_id,
                    "adjustment_status": item.adjustment_status,
                }
            )
        else:
            resolved.append(
                {
                    "work_item_id": item.work_item_id,
                    "disposition": item.disposition,
                    "resolution_reason": item.resolution_reason,
                }
            )
    identity = {
        "task_id": state.task_id,
        "source_state_version": state.state_version,
        "included": included,
        "resolved": resolved,
    }
    digest = sha256(
        json.dumps(
            identity,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return f"operation-agentic-{digest[:24]}"


def begin_agentic_draft_creation(
    state: AgenticPrecheckState,
) -> AgenticPrecheckState:
    """Freeze one operation identity after every work item is resolved."""

    if state.status != "active":
        raise AgenticDraftPreparationError("只有活动任务可以开始创建草稿")
    included = [
        item
        for item in state.work_items
        if item.disposition == "ready_for_draft"
    ]
    if not included:
        raise AgenticDraftPreparationError("没有可纳入草稿的工作项")
    if any(
        item.disposition
        not in {"ready_for_draft", "deferred", "human_review"}
        for item in state.work_items
    ):
        raise AgenticDraftPreparationError("仍有未解决工作项，不能创建草稿")

    next_version = state.state_version + 1
    payload = state.model_dump()
    payload.update(
        {
            "state_version": next_version,
            "status": "draft_creation",
            "draft_operation_id": _draft_operation_id(state),
            "draft_operation_state_version": next_version,
        }
    )
    return AgenticPrecheckState.model_validate(payload)


def build_agentic_draft_request(
    state: AgenticPrecheckState,
    *,
    confirmed_trip_facts: ConfirmedTripFacts,
) -> AgenticDraftCreateRequest:
    """Derive every business field from a frozen program-owned state."""

    if state.status not in {"draft_creation", "operation_status_check"}:
        raise AgenticDraftPreparationError(
            "任务尚未进入草稿创建或状态回查阶段"
        )
    if (
        state.draft_operation_id is None
        or state.draft_operation_state_version is None
    ):
        raise AgenticDraftPreparationError("任务没有固定草稿operation ID")

    included_items = []
    deferred_items = []
    confirmations = []
    policy_rule_ids: set[str] = set()
    total_confirmable = 0
    total_adjustment = 0

    for item in sorted(state.work_items, key=lambda current: current.work_item_id):
        if item.disposition == "ready_for_draft":
            if (
                item.policy_result is None
                or item.material_result is None
                or item.calculation_result is None
            ):
                raise AgenticDraftPreparationError(
                    "可入草稿工作项缺少已核验上游产物"
                )
            included_items.append(
                AgenticDraftIncludedItem(
                    work_item_id=item.work_item_id,
                    material_result=item.material_result,
                    calculation_result=item.calculation_result,
                )
            )
            policy_rule_ids.update(
                rule.rule_id for rule in item.policy_result.material_rules
            )
            policy_rule_ids.update(
                rule.rule_id for rule in item.policy_result.numeric_rules
            )
            total_confirmable += (
                item.calculation_result.total_confirmable_amount_fen
            )
            total_adjustment += (
                item.calculation_result.total_adjustment_amount_fen
            )
            if item.adjustment_confirmation is not None:
                confirmations.append(
                    AgenticAdjustmentConfirmationRecord(
                        request_id=item.adjustment_confirmation.request_id,
                        work_item_id=item.work_item_id,
                        calculation_id=(
                            item.adjustment_confirmation.calculation_id
                        ),
                        adjustment_amount_fen=(
                            item.adjustment_confirmation.adjustment_amount_fen
                        ),
                        confirmed=True,
                        confirmed_state_version=(
                            item.adjustment_confirmation.confirmed_state_version
                        ),
                    )
                )
        elif item.disposition in {"deferred", "human_review"}:
            if item.resolution_reason is None:
                raise AgenticDraftPreparationError(
                    "暂缓或人工复核工作项缺少结构化原因"
                )
            deferred_items.append(
                AgenticDraftDeferredItem(
                    work_item_id=item.work_item_id,
                    disposition=item.disposition,
                    resolution_reason=item.resolution_reason,
                )
            )
        else:
            raise AgenticDraftPreparationError(
                "冻结草稿后发现未解决工作项"
            )

    return AgenticDraftCreateRequest(
        task_id=state.task_id,
        operation_id=state.draft_operation_id,
        state_version=state.draft_operation_state_version,
        confirmed_trip_facts=confirmed_trip_facts,
        policy_rule_ids=tuple(sorted(policy_rule_ids)),
        included_items=tuple(included_items),
        deferred_items=tuple(deferred_items),
        adjustment_confirmations=tuple(confirmations),
        total_confirmable_amount_fen=total_confirmable,
        total_adjustment_amount_fen=total_adjustment,
    )
