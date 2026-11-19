"""Deterministic state transitions for the Precheck travel precheck flow."""

from hashlib import sha256
from typing import Literal

from app.models.material_check import MaterialCheckResult
from app.models.operation_status import OperationStatusResult
from app.models.policy_lookup import PolicyLookupResult
from app.models.precheck_draft import ConfirmedTripFacts, DraftReceipt
from app.models.reimbursement_calculation import (
    ReimbursementCalculationResult,
)
from app.models.travel_precheck_state import (
    PendingUserField,
    PrecheckGoal,
    PrecheckPhase,
    TravelPrecheckState,
)


ToolFailureCode = Literal[
    "service_unavailable",
    "timeout",
    "invalid_result",
]


def _transition(
    state: TravelPrecheckState,
    **updates: object,
) -> TravelPrecheckState:
    payload = state.model_dump()
    payload.update(updates)
    payload["state_version"] = state.state_version + 1
    return TravelPrecheckState.model_validate(payload)


def _require_phase(
    state: TravelPrecheckState,
    expected: PrecheckPhase,
) -> None:
    if state.phase != expected:
        raise ValueError(
            f"当前阶段是{state.phase}，不能记录{expected}阶段的结果"
        )


def _stable_operation_id(
    task_id: str,
    calculation_id: str,
) -> str:
    digest = sha256(f"{task_id}:{calculation_id}".encode("utf-8")).hexdigest()
    return f"operation-{digest[:24]}"


def start_travel_precheck(
    *,
    task_id: str,
    goal: PrecheckGoal,
    confirmed_facts: ConfirmedTripFacts | None = None,
    missing_fields: tuple[PendingUserField, ...] = (),
) -> TravelPrecheckState:
    if goal == "policy_query":
        if missing_fields:
            raise ValueError("纯制度查询不应声明差旅事实缺失")
        return TravelPrecheckState(
            task_id=task_id,
            goal=goal,
            phase="policy_lookup",
            confirmed_facts=confirmed_facts,
        )
    if missing_fields:
        if confirmed_facts is not None:
            raise ValueError("仍有缺失字段时不能提交完整确认事实")
        return TravelPrecheckState(
            task_id=task_id,
            goal=goal,
            phase="collecting_facts",
            pending_user_fields=missing_fields,
            stop_reason="awaiting_user_input",
        )
    if confirmed_facts is None:
        raise ValueError("材料或草稿预审必须提供事实或缺失字段")
    return TravelPrecheckState(
        task_id=task_id,
        goal=goal,
        phase="policy_lookup",
        confirmed_facts=confirmed_facts,
    )


def record_confirmed_facts(
    state: TravelPrecheckState,
    facts: ConfirmedTripFacts,
) -> TravelPrecheckState:
    _require_phase(state, "collecting_facts")
    return _transition(
        state,
        phase="policy_lookup",
        confirmed_facts=facts,
        pending_user_fields=(),
        stop_reason=None,
    )


def record_policy_result(
    state: TravelPrecheckState,
    result: PolicyLookupResult,
) -> TravelPrecheckState:
    _require_phase(state, "policy_lookup")
    if result.task_id != state.task_id:
        raise ValueError("制度查询结果不属于当前任务")

    if state.goal == "policy_query":
        if result.explanation_status == "answered":
            return _transition(
                state,
                phase="completed",
                policy_result=result,
                business_outcome="policy_answered",
                stop_reason="completed",
            )
        if result.explanation_status == "conflict":
            return _transition(
                state,
                phase="stopped",
                policy_result=result,
                business_outcome="needs_review",
                stop_reason="conflict_needs_review",
            )
        return _transition(
            state,
            phase="stopped",
            policy_result=result,
            business_outcome="failed",
            stop_reason="insufficient_evidence",
        )

    if result.execution_status == "verified":
        return _transition(
            state,
            phase="materials_check",
            policy_result=result,
        )
    if result.execution_status == "conflict_needs_review":
        return _transition(
            state,
            phase="stopped",
            policy_result=result,
            business_outcome="needs_review",
            stop_reason="conflict_needs_review",
        )
    return _transition(
        state,
        phase="stopped",
        policy_result=result,
        business_outcome="failed",
        stop_reason="insufficient_evidence",
    )


def record_material_result(
    state: TravelPrecheckState,
    result: MaterialCheckResult,
) -> TravelPrecheckState:
    _require_phase(state, "materials_check")
    if result.task_id != state.task_id:
        raise ValueError("材料检查结果不属于当前任务")
    if result.status == "needs_review":
        return _transition(
            state,
            phase="stopped",
            material_result=result,
            business_outcome="needs_review",
            stop_reason="conflict_needs_review",
        )
    if result.status == "incomplete":
        return _transition(
            state,
            phase="completed",
            material_result=result,
            business_outcome="materials_incomplete",
            stop_reason="completed",
        )
    if state.goal == "material_precheck":
        return _transition(
            state,
            phase="completed",
            material_result=result,
            business_outcome="materials_complete",
            stop_reason="completed",
        )
    return _transition(
        state,
        phase="calculation",
        material_result=result,
    )


def record_calculation_result(
    state: TravelPrecheckState,
    result: ReimbursementCalculationResult,
) -> TravelPrecheckState:
    _require_phase(state, "calculation")
    if result.task_id != state.task_id:
        raise ValueError("金额计算结果不属于当前任务")
    if (
        state.material_result is None
        or result.material_check_id != state.material_result.check_id
    ):
        raise ValueError("金额计算没有引用当前材料检查结果")
    if result.adjustment_required:
        return _transition(
            state,
            phase="awaiting_confirmation",
            calculation_result=result,
            pending_user_fields=("adjustment_confirmation",),
            adjustment_confirmed=False,
            stop_reason="awaiting_user_input",
        )
    return _transition(
        state,
        phase="draft_creation",
        calculation_result=result,
        operation_id=_stable_operation_id(
            state.task_id,
            result.calculation_id,
        ),
        operation_state_version=state.state_version + 1,
    )


def record_adjustment_confirmation(
    state: TravelPrecheckState,
    *,
    confirmed: bool,
) -> TravelPrecheckState:
    _require_phase(state, "awaiting_confirmation")
    if not confirmed:
        return _transition(
            state,
            phase="completed",
            pending_user_fields=(),
            business_outcome="adjustment_declined",
            stop_reason="completed",
        )
    if state.calculation_result is None:
        raise ValueError("缺少金额计算结果")
    return _transition(
        state,
        phase="draft_creation",
        pending_user_fields=(),
        adjustment_confirmed=True,
        operation_id=_stable_operation_id(
            state.task_id,
            state.calculation_result.calculation_id,
        ),
        operation_state_version=state.state_version + 1,
        stop_reason=None,
    )


def record_draft_created(
    state: TravelPrecheckState,
    receipt: DraftReceipt,
) -> TravelPrecheckState:
    _require_phase(state, "draft_creation")
    if state.draft_attempts >= 2:
        raise ValueError("草稿创建尝试次数已耗尽")
    return _transition(
        state,
        phase="completed",
        draft_attempts=state.draft_attempts + 1,
        create_response_timed_out=False,
        draft_receipt=receipt,
        business_outcome="draft_created",
        stop_reason="completed",
    )


def record_draft_timeout(
    state: TravelPrecheckState,
) -> TravelPrecheckState:
    _require_phase(state, "draft_creation")
    if state.draft_attempts >= 2:
        raise ValueError("草稿创建尝试次数已耗尽")
    return _transition(
        state,
        phase="operation_status_check",
        draft_attempts=state.draft_attempts + 1,
        create_response_timed_out=True,
        operation_status_result=None,
    )


def record_operation_status(
    state: TravelPrecheckState,
    result: OperationStatusResult,
) -> TravelPrecheckState:
    _require_phase(state, "operation_status_check")
    if result.operation_id != state.operation_id:
        raise ValueError("状态查询结果不属于当前operation ID")
    if state.status_checks >= 2:
        raise ValueError("操作状态回查次数已耗尽")

    checks = state.status_checks + 1
    common = {
        "status_checks": checks,
        "operation_status_result": result,
    }
    if result.status == "completed":
        return _transition(
            state,
            **common,
            phase="completed",
            create_response_timed_out=False,
            draft_receipt=result.receipt,
            business_outcome="draft_created",
            stop_reason="completed",
        )
    if result.status == "not_started":
        if state.draft_attempts >= 2:
            return _transition(
                state,
                **common,
                phase="stopped",
                create_response_timed_out=False,
                business_outcome="failed",
                stop_reason="tool_failed",
            )
        return _transition(
            state,
            **common,
            phase="draft_creation",
            create_response_timed_out=False,
        )
    if result.status == "in_progress" and checks < 2:
        return _transition(state, **common)
    return _transition(
        state,
        **common,
        phase="stopped",
        create_response_timed_out=False,
        business_outcome="needs_review",
        stop_reason="conflict_needs_review",
    )


def record_tool_failure(
    state: TravelPrecheckState,
    error: ToolFailureCode,
) -> TravelPrecheckState:
    del error  # The typed code is consumed by tracing in the later controller.
    if state.stop_reason is not None:
        raise ValueError("已停止任务不能再次记录工具失败")
    return _transition(
        state,
        phase="stopped",
        pending_user_fields=(),
        create_response_timed_out=False,
        business_outcome="failed",
        stop_reason="tool_failed",
    )


def record_permission_denied(
    state: TravelPrecheckState,
) -> TravelPrecheckState:
    if state.stop_reason not in {None, "awaiting_user_input"}:
        raise ValueError("已终止任务不能重复记录权限拒绝")
    return _transition(
        state,
        phase="stopped",
        pending_user_fields=(),
        create_response_timed_out=False,
        business_outcome="failed",
        stop_reason="permission_denied",
    )
