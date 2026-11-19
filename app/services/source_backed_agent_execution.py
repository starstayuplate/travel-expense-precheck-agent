"""Execute one Guard-approved action for the source-backed V2 Agent."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from typing import Protocol

from app.models.source_backed_agent_action import (
    SourceBackedCandidateAction,
    SourceBackedCandidateSelection,
)
from app.models.source_backed_agent_state import (
    SourceBackedAgentState,
    SourceBackedPendingUserRequest,
    SourceBackedWorkItemState,
    derive_source_backed_package_status,
)
from app.models.source_backed_material_check import (
    SourceBackedMaterialCheckRequest,
)
from app.models.source_backed_material_review import MaterialReviewMode
from app.models.source_backed_operation_status import (
    SourceBackedDraftStatusReceipt,
    SourceBackedOperationStatusRequest,
    SourceBackedOperationStatusResult,
)
from app.models.source_backed_policy_lookup import (
    SourceBackedPolicyLookupRequest,
    SourceBackedPolicyLookupResult,
)
from app.models.source_backed_precheck_draft import (
    SourceBackedDraftCreateRequest,
    SourceBackedPrecheckDraft,
)
from app.models.source_backed_reimbursement_calculation import (
    SourceBackedCalculationRequest,
)
from app.models.source_backed_rule_catalog import SourceBackedRuleCatalog
from app.models.source_backed_user_input import SourceBackedUserResponse
from app.services.source_backed_agent_guard import (
    SourceBackedGuardDecision,
    guard_source_backed_agent_selection,
)
from app.services.source_backed_material_checker import (
    check_source_backed_materials,
)
from app.services.source_backed_material_reviewer import (
    DeterministicStructuredMaterialReviewer,
    MaterialReviewRunner,
    attach_material_review,
    build_material_review_request,
    run_material_review,
)
from app.services.source_backed_precheck_draft_store import (
    SourceBackedDraftOperationConflict,
    SourceBackedDraftPrerequisiteError,
    SourceBackedDraftResponseTimeout,
)
from app.services.source_backed_reimbursement_calculator import (
    calculate_source_backed_reimbursement,
)
from app.services.source_backed_agent_user_transitions import (
    record_source_backed_user_response,
)


PolicyLookupRunner = Callable[
    [SourceBackedPolicyLookupRequest],
    Awaitable[SourceBackedPolicyLookupResult],
]


class SourceBackedDraftPort(Protocol):
    def create_draft(
        self,
        request: SourceBackedDraftCreateRequest,
        *,
        catalog: SourceBackedRuleCatalog,
        simulate_response_timeout: bool = False,
    ) -> SourceBackedPrecheckDraft: ...

    def get_operation_status(
        self,
        request: SourceBackedOperationStatusRequest,
    ) -> SourceBackedOperationStatusResult: ...


@dataclass(frozen=True)
class SourceBackedAgentStepResult:
    selection: SourceBackedCandidateSelection
    guard: SourceBackedGuardDecision
    previous_state_version: int
    state: SourceBackedAgentState
    action_applied: bool
    tool_executed: bool


class SourceBackedAgentExecutionKernel:
    """Map exactly one revalidated candidate to one controlled transition."""

    def __init__(
        self,
        *,
        catalog: SourceBackedRuleCatalog,
        policy_lookup: PolicyLookupRunner,
        draft_port: SourceBackedDraftPort | None = None,
        material_reviewer: MaterialReviewRunner | None = None,
        material_review_mode: MaterialReviewMode = "deterministic_structured",
    ) -> None:
        self._catalog = catalog
        self._policy_lookup = policy_lookup
        self._draft_port = draft_port
        self._material_reviewer = (
            material_reviewer or DeterministicStructuredMaterialReviewer()
        )
        self._material_review_mode = material_review_mode

    async def execute_one(
        self,
        state: SourceBackedAgentState,
        selection: SourceBackedCandidateSelection,
        *,
        simulate_draft_response_timeout: bool = False,
    ) -> SourceBackedAgentStepResult:
        guard = guard_source_backed_agent_selection(
            state,
            selection,
            catalog=self._catalog,
        )
        if not guard.allowed:
            return SourceBackedAgentStepResult(
                selection=selection,
                guard=guard,
                previous_state_version=state.state_version,
                state=state,
                action_applied=False,
                tool_executed=False,
            )
        candidate = guard.candidate
        if candidate is None:
            raise RuntimeError("Guard允许结果缺少候选动作")

        tool_executed = candidate.action_type not in {
            "request_user_input",
            "request_human_review",
        }
        if candidate.action_type == "lookup_policy":
            updated = await self._execute_policy_lookup(state, candidate)
        elif candidate.action_type == "check_materials":
            updated = await self._execute_material_check(state, candidate)
        elif candidate.action_type == "calculate_reimbursement":
            updated = self._execute_calculation(state, candidate)
        elif candidate.action_type == "request_user_input":
            updated = _start_user_request(state, candidate)
        elif candidate.action_type == "request_human_review":
            updated = _route_human_review(state, candidate)
        elif candidate.action_type == "create_draft":
            updated = self._execute_draft_creation(
                state,
                simulate_response_timeout=simulate_draft_response_timeout,
            )
        elif candidate.action_type == "get_operation_status":
            updated = self._execute_operation_status(state)
        else:
            raise RuntimeError(f"未实现的V2 Agent动作：{candidate.action_type}")

        if updated.state_version != state.state_version + 1:
            raise RuntimeError("一次Agent动作必须且只能生成一个新状态版本")
        return SourceBackedAgentStepResult(
            selection=selection,
            guard=guard,
            previous_state_version=state.state_version,
            state=updated,
            action_applied=True,
            tool_executed=tool_executed,
        )

    def apply_user_response(
        self,
        state: SourceBackedAgentState,
        response: SourceBackedUserResponse,
    ) -> SourceBackedAgentState:
        updated = record_source_backed_user_response(state, response)
        if updated.state_version != state.state_version + 1:
            raise RuntimeError("一次用户回答必须且只能生成一个新状态版本")
        return updated

    async def _execute_policy_lookup(
        self,
        state: SourceBackedAgentState,
        candidate: SourceBackedCandidateAction,
    ) -> SourceBackedAgentState:
        work_item_id = candidate.target_work_item_ids[0]
        item = _item(state, work_item_id)
        assert candidate.policy_purpose is not None
        request = SourceBackedPolicyLookupRequest(
            task_id=state.task_id,
            session_id=_policy_session_id(
                state.task_id,
                work_item_id,
                candidate.policy_purpose,
            ),
            question=_policy_question(
                category=item.category,
                purpose=candidate.policy_purpose,
                rule_ids=candidate.requested_rule_ids,
                catalog=self._catalog,
                as_of=state.application.as_of,
            ),
            requested_rule_ids=candidate.requested_rule_ids,
        )
        result = await self._policy_lookup(request)
        if result.task_id != state.task_id:
            raise ValueError("制度检索工具返回了其他任务的结果")
        field = (
            "material_policy_result"
            if candidate.policy_purpose == "material_requirements"
            else "calculation_policy_result"
        )
        return _replace_item(state, work_item_id, **{field: result})

    async def _execute_material_check(
        self,
        state: SourceBackedAgentState,
        candidate: SourceBackedCandidateAction,
    ) -> SourceBackedAgentState:
        work_item_id = candidate.target_work_item_ids[0]
        item = _item(state, work_item_id)
        policy = item.material_policy_result
        if policy is None:
            raise ValueError("材料检查缺少材料制度检索结果")
        request = SourceBackedMaterialCheckRequest(
                task_id=state.task_id,
                work_item_id=work_item_id,
                application=state.application,
                policy_lookup_result=policy,
            )
        result = check_source_backed_materials(
            request,
            catalog=self._catalog,
        )
        semantic_review_allowed = not any(
            issue.severity in {"blocking", "user_input"}
            for issue in result.issues
        )
        if semantic_review_allowed:
            review_request = build_material_review_request(
                request,
                result,
                catalog=self._catalog,
            )
            semantic_review = await run_material_review(
                review_request,
                reviewer=self._material_reviewer,
                mode=self._material_review_mode,
            )
            result = attach_material_review(result, semantic_review)
        return _replace_item(state, work_item_id, material_result=result)

    def _execute_calculation(
        self,
        state: SourceBackedAgentState,
        candidate: SourceBackedCandidateAction,
    ) -> SourceBackedAgentState:
        work_item_id = candidate.target_work_item_ids[0]
        item = _item(state, work_item_id)
        if item.material_result is None or item.calculation_policy_result is None:
            raise ValueError("金额计算缺少材料检查或金额制度检索结果")
        result = calculate_source_backed_reimbursement(
            SourceBackedCalculationRequest(
                task_id=state.task_id,
                work_item_id=work_item_id,
                application=state.application,
                policy_lookup_result=item.calculation_policy_result,
                material_check_result=item.material_result,
            ),
            catalog=self._catalog,
        )
        updates: dict[str, object] = {"calculation_result": result}
        if result.status == "calculated_no_adjustment":
            updates["adjustment_status"] = "not_required"
            if item.material_result.materials_allow_draft_entry:
                updates["disposition"] = "ready_for_draft"
        elif result.status == "calculated_adjustment_proposed":
            updates["adjustment_status"] = "pending_confirmation"
        return _replace_item(state, work_item_id, **updates)

    def _execute_draft_creation(
        self,
        state: SourceBackedAgentState,
        *,
        simulate_response_timeout: bool,
    ) -> SourceBackedAgentState:
        if self._draft_port is None:
            raise RuntimeError("草稿创建动作缺少draft_port")
        next_version = state.state_version + 1
        operation_id = state.draft_operation_id or _draft_operation_id(state)
        request = SourceBackedDraftCreateRequest(
            task_id=state.task_id,
            operation_id=operation_id,
            state_version=next_version,
            application=state.application,
            material_results=tuple(
                item.material_result
                for item in state.work_items
                if item.material_result is not None
            ),
            calculation_results=tuple(
                item.calculation_result
                for item in state.work_items
                if item.calculation_result is not None
            ),
            adjustment_confirmations=tuple(
                item.adjustment_confirmation
                for item in state.work_items
                if item.adjustment_confirmation is not None
            ),
        )
        try:
            draft = self._draft_port.create_draft(
                request,
                catalog=self._catalog,
                simulate_response_timeout=simulate_response_timeout,
            )
        except SourceBackedDraftResponseTimeout:
            return _replace_state(
                state,
                status="operation_status_check",
                draft_operation_id=operation_id,
                operation_status_result=None,
            )
        except SourceBackedDraftPrerequisiteError:
            return _replace_state(
                state,
                status="stopped",
                draft_operation_id=operation_id,
                last_error_code="draft_prerequisite_error",
            )
        except SourceBackedDraftOperationConflict:
            return _replace_state(
                state,
                status="stopped",
                draft_operation_id=operation_id,
                last_error_code="draft_operation_conflict",
            )
        return _record_completed_draft(state, draft=draft)

    def _execute_operation_status(
        self,
        state: SourceBackedAgentState,
    ) -> SourceBackedAgentState:
        if self._draft_port is None or state.draft_operation_id is None:
            raise RuntimeError("操作状态回查缺少draft_port或operation_id")
        result = self._draft_port.get_operation_status(
            SourceBackedOperationStatusRequest(
                operation_id=state.draft_operation_id
            )
        )
        if result.status == "completed":
            if result.receipt is None:
                raise ValueError("已完成操作缺少草稿回执")
            return _record_completed_receipt(state, result=result)
        if result.status in {"unknown", "not_started"}:
            return _replace_state(
                state,
                status="active",
                operation_status_result=result,
            )
        if result.status == "failed":
            return _replace_state(
                state,
                status="stopped",
                operation_status_result=result,
                last_error_code="draft_prerequisite_error",
            )
        return _replace_state(
            state,
            status="operation_status_check",
            operation_status_result=result,
        )


def _start_user_request(
    state: SourceBackedAgentState,
    candidate: SourceBackedCandidateAction,
) -> SourceBackedAgentState:
    if candidate.user_input_kind is None:
        raise ValueError("用户请求候选缺少输入类型")
    next_version = state.state_version + 1
    identity = (
        f"{state.task_id}:{next_version}:{candidate.candidate_id}:"
        f"{candidate.user_input_kind}"
    )
    request = SourceBackedPendingUserRequest(
        request_id=f"source-user-{sha256(identity.encode()).hexdigest()[:20]}",
        candidate_id=candidate.candidate_id,
        input_kind=candidate.user_input_kind,
        target_work_item_ids=candidate.target_work_item_ids,
        created_state_version=next_version,
    )
    return _replace_state(
        state,
        status="awaiting_user_input",
        pending_user_request=request,
    )


def _route_human_review(
    state: SourceBackedAgentState,
    candidate: SourceBackedCandidateAction,
) -> SourceBackedAgentState:
    work_item_id = candidate.target_work_item_ids[0]
    return _replace_item_and_state(
        state,
        work_item_id,
        item_updates={"disposition": "human_review"},
        state_updates={},
    )


def _record_completed_draft(
    state: SourceBackedAgentState,
    *,
    draft: SourceBackedPrecheckDraft,
) -> SourceBackedAgentState:
    receipt = SourceBackedDraftStatusReceipt(
        draft_id=draft.draft_id,
        task_id=draft.task_id,
        state_version=draft.state_version,
        catalog_version=draft.catalog_version,
        total_claimed_amount_fen=draft.total_claimed_amount_fen,
        total_confirmable_amount_fen=draft.total_confirmable_amount_fen,
        total_adjustment_amount_fen=draft.total_adjustment_amount_fen,
        payload_hash=draft.payload_hash,
        created_at=draft.created_at,
    )
    return _complete_state(
        state,
        operation_id=draft.operation_id,
        draft=draft,
        receipt=receipt,
        operation_status_result=None,
    )


def _record_completed_receipt(
    state: SourceBackedAgentState,
    *,
    result: SourceBackedOperationStatusResult,
) -> SourceBackedAgentState:
    assert result.receipt is not None
    return _complete_state(
        state,
        operation_id=result.operation_id,
        draft=None,
        receipt=result.receipt,
        operation_status_result=result,
    )


def _complete_state(
    state: SourceBackedAgentState,
    *,
    operation_id: str,
    draft: SourceBackedPrecheckDraft | None,
    receipt: SourceBackedDraftStatusReceipt,
    operation_status_result: SourceBackedOperationStatusResult | None,
) -> SourceBackedAgentState:
    next_version = state.state_version + 1
    items = []
    for item in state.work_items:
        payload = item.model_dump()
        payload.update(
            disposition="included_in_draft",
            last_changed_version=next_version,
        )
        items.append(payload)
    return _replace_state(
        state,
        status="completed",
        work_items=items,
        draft_operation_id=operation_id,
        draft=draft,
        draft_receipt=receipt,
        operation_status_result=operation_status_result,
        last_error_code=None,
    )


def _replace_item(
    state: SourceBackedAgentState,
    work_item_id: str,
    **updates: object,
) -> SourceBackedAgentState:
    return _replace_item_and_state(
        state,
        work_item_id,
        item_updates=updates,
        state_updates={},
    )


def _replace_item_and_state(
    state: SourceBackedAgentState,
    work_item_id: str,
    *,
    item_updates: dict[str, object],
    state_updates: dict[str, object],
) -> SourceBackedAgentState:
    next_version = state.state_version + 1
    items = []
    found = False
    for item in state.work_items:
        payload = item.model_dump()
        if item.work_item_id == work_item_id:
            found = True
            payload.update(item_updates)
            payload["last_changed_version"] = next_version
        items.append(payload)
    if not found:
        raise ValueError(f"状态中不存在工作项：{work_item_id}")
    if state.status == "active" and "status" not in state_updates:
        state_updates = {
            **state_updates,
            "status": derive_source_backed_package_status(
                item["disposition"] for item in items
            ),
        }
    return _replace_state(
        state,
        work_items=items,
        **state_updates,
    )


def _replace_state(
    state: SourceBackedAgentState,
    **updates: object,
) -> SourceBackedAgentState:
    payload = state.model_dump()
    payload.update(updates)
    payload["state_version"] = state.state_version + 1
    return SourceBackedAgentState.model_validate(payload)


def _item(
    state: SourceBackedAgentState,
    work_item_id: str,
) -> SourceBackedWorkItemState:
    return next(
        item for item in state.work_items if item.work_item_id == work_item_id
    )


def _policy_session_id(task_id: str, work_item_id: str, purpose: str) -> str:
    digest = sha256(f"{task_id}:{work_item_id}:{purpose}".encode()).hexdigest()
    return f"source-{digest[:24]}"


def _policy_question(
    *,
    category: str,
    purpose: str,
    rule_ids: tuple[str, ...],
    catalog: SourceBackedRuleCatalog,
    as_of: date,
) -> str:
    purpose_text = (
        "材料要求" if purpose == "material_requirements" else "金额计算"
    )
    evidence_by_id = {
        item.evidence_id: item for item in catalog.evidence_fragments
    }
    source_by_id = {item.source_id: item for item in catalog.sources}
    evidence_hints: list[str] = []
    seen_evidence_ids: set[str] = set()
    for rule_id in rule_ids:
        rule = catalog.rule_by_id(rule_id)
        for evidence_id in rule.evidence_ids:
            if evidence_id in seen_evidence_ids:
                continue
            seen_evidence_ids.add(evidence_id)
            fragment = evidence_by_id[evidence_id]
            source = source_by_id[fragment.source_id]
            evidence_hints.append(
                f"《{source.title}》：{fragment.source_text}"
            )
    question = (
        f"检索{category}工作项在申请基准日期{as_of}适用的{purpose_text}制度证据。"
        "只使用该日期适用且已标记为有效版本的差旅制度，不得用历史失效版本替代。"
        f"目标结构化规则：{', '.join(rule_ids)}。"
        f"请定位以下已审核规则摘录对应的原文证据：{'；'.join(evidence_hints)}"
    )
    return question[:2000]


def _draft_operation_id(state: SourceBackedAgentState) -> str:
    calculation_ids = ":".join(
        item.calculation_result.calculation_id
        for item in sorted(state.work_items, key=lambda value: value.work_item_id)
        if item.calculation_result is not None
    )
    digest = sha256(f"{state.task_id}:{calculation_ids}".encode()).hexdigest()
    return f"source-op-{digest[:24]}"
