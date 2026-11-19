"""Deterministic work-item transitions for PRECHECK-AGENT-01."""

from hashlib import sha256

from app.models.agentic_precheck_state import (
    AdjustmentConfirmationResponse,
    AgenticPrecheckState,
    CompletedAdjustmentConfirmation,
    PendingAdjustmentConfirmation,
    PendingFactRequestItem,
    PendingUserFactRequest,
    PendingUserFactResponse,
    PrecheckWorkItemState,
    ResolvedWorkItemFact,
)
from app.models.agentic_precheck_draft import AgenticDraftReceipt
from app.models.agentic_precheck_operation import (
    AgenticDraftOperationStatusResult,
)
from app.models.material_check import MaterialCheckResult
from app.models.policy_lookup import PolicyLookupResult
from app.models.reimbursement_calculation import (
    ReimbursementCalculationResult,
)


def _find_item(
    state: AgenticPrecheckState,
    work_item_id: str,
) -> PrecheckWorkItemState:
    item = next(
        (
            current
            for current in state.work_items
            if current.work_item_id == work_item_id
        ),
        None,
    )
    if item is None:
        raise ValueError("任务状态中不存在目标工作项")
    return item


def _require_active(
    state: AgenticPrecheckState,
    item: PrecheckWorkItemState,
) -> None:
    if state.status != "active":
        raise ValueError("只有活动任务可以记录工具结果")
    if item.disposition != "active":
        raise ValueError("只有活动工作项可以记录工具结果")


def _replace_item(
    state: AgenticPrecheckState,
    work_item_id: str,
    **updates: object,
) -> AgenticPrecheckState:
    return _replace_item_and_state(
        state,
        work_item_id,
        item_updates=updates,
    )


def _replace_item_and_state(
    state: AgenticPrecheckState,
    work_item_id: str,
    *,
    item_updates: dict[str, object],
    state_updates: dict[str, object] | None = None,
) -> AgenticPrecheckState:
    next_version = state.state_version + 1
    updated_items = []
    found = False
    for item in state.work_items:
        if item.work_item_id != work_item_id:
            updated_items.append(item.model_dump())
            continue
        payload = item.model_dump()
        payload.update(item_updates)
        payload["last_changed_version"] = next_version
        updated_items.append(payload)
        found = True
    if not found:
        raise ValueError("任务状态中不存在目标工作项")

    state_payload = state.model_dump()
    if state_updates is not None:
        state_payload.update(state_updates)
    state_payload["state_version"] = next_version
    state_payload["work_items"] = updated_items
    return AgenticPrecheckState.model_validate(state_payload)


def _adjustment_request_id(
    state: AgenticPrecheckState,
    work_item_id: str,
    calculation_id: str,
) -> str:
    identity = ":".join(
        (
            state.task_id,
            str(state.state_version),
            work_item_id,
            calculation_id,
        )
    )
    digest = sha256(identity.encode("utf-8")).hexdigest()
    return f"adjustment-request-{digest[:20]}"


def _fact_request_id(
    state: AgenticPrecheckState,
    request_items: tuple[PendingFactRequestItem, ...],
) -> str:
    identity = ":".join(
        (
            state.task_id,
            str(state.state_version),
            *(f"{item.work_item_id}:{item.field}" for item in request_items),
        )
    )
    return f"fact-request-{sha256(identity.encode('utf-8')).hexdigest()[:20]}"


def start_combined_user_fact_request(
    state: AgenticPrecheckState,
    target_work_item_ids: tuple[str, ...],
) -> AgenticPrecheckState:
    """Create exactly one request containing every currently pending fact."""

    if state.status != "active":
        raise ValueError("只有活动任务可以发起用户事实询问")
    expected_ids = tuple(
        sorted(
            item.work_item_id
            for item in state.work_items
            if item.disposition == "active" and item.pending_fact_fields
        )
    )
    if not expected_ids or tuple(sorted(target_work_item_ids)) != expected_ids:
        raise ValueError("组合询问必须覆盖全部活动工作项的待补充事实")

    request_items = tuple(
        PendingFactRequestItem(work_item_id=item.work_item_id, field=field)
        for item in sorted(state.work_items, key=lambda current: current.work_item_id)
        if item.work_item_id in expected_ids
        for field in sorted(item.pending_fact_fields)
    )
    next_version = state.state_version + 1
    request = PendingUserFactRequest(
        request_id=_fact_request_id(state, request_items),
        items=request_items,
        created_state_version=next_version,
    )
    payload = state.model_dump()
    payload.update(
        {
            "state_version": next_version,
            "status": "awaiting_user_input",
            "pending_user_request": request.model_dump(),
            "stop_reason": "awaiting_user_input",
        }
    )
    return AgenticPrecheckState.model_validate(payload)


def record_combined_user_fact_response(
    state: AgenticPrecheckState,
    response: PendingUserFactResponse,
) -> AgenticPrecheckState:
    """Atomically resolve every field in the current combined request."""

    request = state.pending_user_request
    if state.status != "awaiting_user_input" or request is None:
        raise ValueError("当前任务没有等待处理的用户事实请求")
    if response.request_id != request.request_id:
        raise ValueError("用户事实回答不属于当前请求")

    expected_keys = {
        (item.work_item_id, item.field) for item in request.items
    }
    response_by_key = {
        (item.work_item_id, item.field): item for item in response.items
    }
    if set(response_by_key) != expected_keys:
        raise ValueError("用户事实回答必须完整且只能覆盖当前请求")

    next_version = state.state_version + 1
    updated_items = []
    for item in state.work_items:
        answers = [
            answer
            for (work_item_id, _), answer in response_by_key.items()
            if work_item_id == item.work_item_id
        ]
        if not answers:
            updated_items.append(item.model_dump())
            continue

        answered_fields = {answer.field for answer in answers}
        resolved = [*item.resolved_facts]
        resolved.extend(
            ResolvedWorkItemFact(field=answer.field, value=answer.value)
            for answer in answers
        )
        item_payload = item.model_dump()
        item_payload.update(
            {
                "pending_fact_fields": tuple(
                    field
                    for field in item.pending_fact_fields
                    if field not in answered_fields
                ),
                "resolved_facts": tuple(
                    fact.model_dump()
                    for fact in sorted(resolved, key=lambda fact: fact.field)
                ),
                "last_changed_version": next_version,
            }
        )
        updated_items.append(item_payload)

    payload = state.model_dump()
    payload.update(
        {
            "state_version": next_version,
            "status": "active",
            "work_items": updated_items,
            "pending_user_request": None,
            "stop_reason": None,
        }
    )
    return AgenticPrecheckState.model_validate(payload)


def defer_risky_work_item(
    state: AgenticPrecheckState,
    work_item_id: str,
) -> AgenticPrecheckState:
    item = _find_item(state, work_item_id)
    _require_active(state, item)
    if "suspected_duplicate" not in item.risk_flags:
        raise ValueError("当前工作项没有允许暂缓的风险标记")
    return _replace_item(
        state,
        work_item_id,
        pending_fact_fields=(),
        disposition="deferred",
        resolution_reason="suspected_duplicate",
    )


def request_risky_work_item_human_review(
    state: AgenticPrecheckState,
    work_item_id: str,
) -> AgenticPrecheckState:
    item = _find_item(state, work_item_id)
    _require_active(state, item)
    if "suspected_duplicate" not in item.risk_flags:
        raise ValueError("当前工作项没有需要人工复核的风险标记")
    return _replace_item(
        state,
        work_item_id,
        pending_fact_fields=(),
        disposition="human_review",
        resolution_reason="suspected_duplicate",
    )


def record_work_item_policy_result(
    state: AgenticPrecheckState,
    work_item_id: str,
    result: PolicyLookupResult,
) -> AgenticPrecheckState:
    item = _find_item(state, work_item_id)
    _require_active(state, item)
    if item.policy_status != "not_started":
        raise ValueError("工作项制度查询已经完成")
    if result.task_id != state.task_id:
        raise ValueError("制度查询结果不属于当前任务")

    if result.execution_status == "verified":
        if not result.material_rules or not result.numeric_rules:
            raise ValueError("工作项核验结果必须同时包含材料和数字规则")
        categories = {rule.category for rule in result.numeric_rules}
        if categories != {item.expense_category}:
            raise ValueError("制度数字规则类别与工作项不一致")
        return _replace_item(
            state,
            work_item_id,
            policy_status="verified",
            policy_result=result,
        )
    if result.execution_status == "conflict_needs_review":
        return _replace_item(
            state,
            work_item_id,
            policy_status="needs_review",
            policy_result=result,
            pending_fact_fields=(),
            disposition="human_review",
            resolution_reason="policy_conflict",
        )
    if result.execution_status == "insufficient_evidence":
        return _replace_item(
            state,
            work_item_id,
            policy_status="failed",
            policy_result=result,
            pending_fact_fields=(),
            disposition="deferred",
            resolution_reason="missing_evidence",
        )
    raise ValueError("工作项制度查询必须请求可执行规则")


def record_work_item_material_result(
    state: AgenticPrecheckState,
    work_item_id: str,
    result: MaterialCheckResult,
) -> AgenticPrecheckState:
    item = _find_item(state, work_item_id)
    _require_active(state, item)
    if item.policy_status != "verified" or item.policy_result is None:
        raise ValueError("材料检查要求已核验制度规则")
    if item.material_status != "not_started":
        raise ValueError("工作项材料检查已经完成")
    if result.task_id != state.task_id:
        raise ValueError("材料检查结果不属于当前任务")
    used_rule_ids = {
        rule_id
        for requirement in result.requirements
        for rule_id in requirement.source_rule_ids
    }
    allowed_rule_ids = {
        rule.rule_id for rule in item.policy_result.material_rules
    }
    if not used_rule_ids.issubset(allowed_rule_ids):
        raise ValueError("材料检查使用了当前工作项之外的制度规则")

    common = {
        "material_status": result.status,
        "material_result": result,
    }
    if result.status == "complete":
        return _replace_item(state, work_item_id, **common)
    if result.status == "needs_review":
        return _replace_item(
            state,
            work_item_id,
            **common,
            pending_fact_fields=(),
            disposition="human_review",
            resolution_reason="policy_conflict",
        )
    return _replace_item(
        state,
        work_item_id,
        **common,
        pending_fact_fields=(),
        disposition="deferred",
        resolution_reason="missing_evidence",
    )


def record_work_item_calculation_result(
    state: AgenticPrecheckState,
    work_item_id: str,
    result: ReimbursementCalculationResult,
) -> AgenticPrecheckState:
    item = _find_item(state, work_item_id)
    _require_active(state, item)
    if item.material_status != "complete" or item.material_result is None:
        raise ValueError("金额计算要求完整材料检查结果")
    if item.calculation_status != "not_started":
        raise ValueError("工作项金额已经计算")
    if item.pending_fact_fields:
        raise ValueError("工作项仍有待补充事实，不能计算金额")
    if item.risk_flags:
        raise ValueError("风险未解除的工作项不能自动计算并进入草稿")
    if result.task_id != state.task_id:
        raise ValueError("金额计算结果不属于当前任务")
    if result.material_check_id != item.material_result.check_id:
        raise ValueError("金额计算没有引用当前工作项材料结果")
    if any(
        line.category != item.expense_category for line in result.lines
    ):
        raise ValueError("金额计算结果类别与工作项不一致")
    if item.policy_result is None:
        raise ValueError("金额计算缺少工作项制度结果")
    allowed_rule_ids = {
        rule.rule_id for rule in item.policy_result.numeric_rules
    }
    if any(line.rule_id not in allowed_rule_ids for line in result.lines):
        raise ValueError("金额计算使用了当前工作项之外的制度规则")

    if result.adjustment_required:
        next_version = state.state_version + 1
        request = PendingAdjustmentConfirmation(
            request_id=_adjustment_request_id(
                state,
                work_item_id,
                result.calculation_id,
            ),
            work_item_id=work_item_id,
            claimed_amount_fen=result.total_claimed_amount_fen,
            confirmable_amount_fen=result.total_confirmable_amount_fen,
            adjustment_amount_fen=result.total_adjustment_amount_fen,
            created_state_version=next_version,
        )
        return _replace_item_and_state(
            state,
            work_item_id,
            item_updates={
                "calculation_status": "completed",
                "calculation_result": result,
                "adjustment_status": "pending_confirmation",
            },
            state_updates={
                "status": "awaiting_user_input",
                "pending_adjustment_confirmation": request.model_dump(),
                "stop_reason": "awaiting_user_input",
            },
        )
    return _replace_item(
        state,
        work_item_id,
        calculation_status="completed",
        calculation_result=result,
        adjustment_status="not_applicable",
        disposition="ready_for_draft",
    )


def record_adjustment_confirmation_response(
    state: AgenticPrecheckState,
    response: AdjustmentConfirmationResponse,
) -> AgenticPrecheckState:
    """Accept or decline the exact currently pending adjustment."""

    request = state.pending_adjustment_confirmation
    if state.status != "awaiting_user_input" or request is None:
        raise ValueError("当前任务没有等待处理的调减确认")
    if response.request_id != request.request_id:
        raise ValueError("调减确认回答不属于当前请求")

    item = _find_item(state, request.work_item_id)
    calculation = item.calculation_result
    if (
        item.adjustment_status != "pending_confirmation"
        or calculation is None
    ):
        raise ValueError("调减确认请求缺少有效的工作项计算结果")

    common_state_updates = {
        "status": "active",
        "pending_adjustment_confirmation": None,
        "stop_reason": None,
    }
    if response.accepted:
        next_version = state.state_version + 1
        confirmation = CompletedAdjustmentConfirmation(
            request_id=request.request_id,
            calculation_id=calculation.calculation_id,
            adjustment_amount_fen=request.adjustment_amount_fen,
            confirmed_state_version=next_version,
        )
        return _replace_item_and_state(
            state,
            item.work_item_id,
            item_updates={
                "adjustment_status": "confirmed",
                "adjustment_confirmation": confirmation.model_dump(),
                "disposition": "ready_for_draft",
            },
            state_updates=common_state_updates,
        )

    return _replace_item_and_state(
        state,
        item.work_item_id,
        item_updates={
            "adjustment_status": "declined",
            "adjustment_confirmation": None,
            "disposition": "deferred",
            "resolution_reason": "adjustment_declined",
        },
        state_updates=common_state_updates,
    )


def record_agentic_draft_timeout(
    state: AgenticPrecheckState,
) -> AgenticPrecheckState:
    if state.status != "draft_creation":
        raise ValueError("只有草稿创建阶段可以记录响应超时")
    payload = state.model_dump()
    payload.update(
        {
            "state_version": state.state_version + 1,
            "status": "operation_status_check",
        }
    )
    return AgenticPrecheckState.model_validate(payload)


def record_agentic_draft_created(
    state: AgenticPrecheckState,
    receipt: AgenticDraftReceipt,
) -> AgenticPrecheckState:
    if state.status not in {"draft_creation", "operation_status_check"}:
        raise ValueError("当前任务不在草稿创建或回查阶段")
    if (
        state.draft_operation_id is None
        or state.draft_operation_state_version is None
        or receipt.task_id != state.task_id
        or receipt.operation_id != state.draft_operation_id
        or receipt.state_version != state.draft_operation_state_version
    ):
        raise ValueError("草稿回执不属于当前固定操作")

    included_ids = tuple(
        sorted(
            item.work_item_id
            for item in state.work_items
            if item.disposition == "ready_for_draft"
        )
    )
    deferred_ids = tuple(
        sorted(
            item.work_item_id
            for item in state.work_items
            if item.disposition in {"deferred", "human_review"}
        )
    )
    if (
        receipt.included_work_item_ids != included_ids
        or receipt.deferred_work_item_ids != deferred_ids
    ):
        raise ValueError("草稿回执工作项集合与当前任务不一致")

    next_version = state.state_version + 1
    updated_items = []
    for item in state.work_items:
        item_payload = item.model_dump()
        if item.work_item_id in included_ids:
            item_payload.update(
                {
                    "disposition": "included_in_draft",
                    "last_changed_version": next_version,
                }
            )
        updated_items.append(item_payload)

    payload = state.model_dump()
    payload.update(
        {
            "state_version": next_version,
            "status": "completed",
            "work_items": updated_items,
            "draft_receipt": receipt.model_dump(),
            "business_outcome": "draft_created",
            "stop_reason": "completed",
        }
    )
    return AgenticPrecheckState.model_validate(payload)


def record_agentic_operation_status(
    state: AgenticPrecheckState,
    result: AgenticDraftOperationStatusResult,
) -> AgenticPrecheckState:
    if state.status != "operation_status_check":
        raise ValueError("只有状态回查阶段可以记录operation结果")
    if result.operation_id != state.draft_operation_id:
        raise ValueError("operation回查结果不属于当前任务")
    if result.status == "completed":
        if result.receipt is None:
            raise ValueError("已完成operation缺少草稿回执")
        return record_agentic_draft_created(state, result.receipt)

    payload = state.model_dump()
    payload["state_version"] = state.state_version + 1
    return AgenticPrecheckState.model_validate(payload)


def record_agentic_draft_failure(
    state: AgenticPrecheckState,
) -> AgenticPrecheckState:
    if state.status not in {"draft_creation", "operation_status_check"}:
        raise ValueError("当前任务不在草稿创建或回查阶段")
    payload = state.model_dump()
    payload.update(
        {
            "state_version": state.state_version + 1,
            "status": "stopped",
            "business_outcome": "failed",
            "stop_reason": "tool_failed",
        }
    )
    return AgenticPrecheckState.model_validate(payload)
