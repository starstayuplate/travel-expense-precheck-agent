"""Validate and apply one complete user response to a paused V2 Agent."""

from __future__ import annotations

from app.models.source_backed_agent_state import (
    SourceBackedAgentState,
    derive_source_backed_package_status,
)
from app.models.source_backed_precheck_draft import AdjustmentConfirmation
from app.models.source_backed_precheck_input import (
    LocalTransportExpenseInput,
    SourceBackedPrecheckApplication,
    TransportExpenseInput,
)
from app.models.source_backed_user_input import (
    SourceBackedUserResponse,
    SourceBackedWorkItemInputUpdate,
)


def record_source_backed_user_response(
    state: SourceBackedAgentState,
    response: SourceBackedUserResponse,
) -> SourceBackedAgentState:
    """Apply exactly the fields requested by the current paused state."""

    pending = state.pending_user_request
    if state.status != "awaiting_user_input" or pending is None:
        raise ValueError("当前Agent没有等待处理的用户请求")
    if response.request_id != pending.request_id:
        raise ValueError("用户回答不属于当前请求")

    if pending.input_kind == "adjustment_confirmation":
        return _record_adjustment_decisions(state, response)
    return _record_application_updates(state, response)


def _record_application_updates(
    state: SourceBackedAgentState,
    response: SourceBackedUserResponse,
) -> SourceBackedAgentState:
    pending = state.pending_user_request
    assert pending is not None
    if response.adjustment_decisions:
        raise ValueError("当前用户请求不接受核减决定")
    updates = {item.work_item_id: item for item in response.input_updates}
    if set(updates) != set(pending.target_work_item_ids):
        raise ValueError("用户回答必须完整且只能覆盖当前请求工作项")
    if pending.input_kind == "missing_structured_fact":
        if any(item.replacement_materials for item in updates.values()):
            raise ValueError("结构化事实请求不能同时替换材料")
        for update in updates.values():
            _validate_missing_fact_update(state.application, update)
    elif pending.input_kind == "material_supplement":
        if any(not item.replacement_materials for item in updates.values()):
            raise ValueError("材料补交请求必须提供目标工作项的完整替换材料集")
    else:
        raise ValueError("当前请求不是申请数据更新请求")

    application_payload = state.application.model_dump()
    material_values = list(state.application.materials)
    for work_item_id, update in updates.items():
        application_payload[_application_field(update.category)] = (
            update.replacement_expense.model_dump()
        )
        if pending.input_kind == "material_supplement":
            material_values = [
                item
                for item in material_values
                if item.work_item_id != work_item_id
            ]
            material_values.extend(update.replacement_materials)
    application_payload["materials"] = [
        item.model_dump() for item in material_values
    ]
    application = SourceBackedPrecheckApplication.model_validate(
        application_payload
    )

    next_version = state.state_version + 1
    item_payloads = []
    for item in state.work_items:
        payload = item.model_dump()
        update = updates.get(item.work_item_id)
        if update is not None:
            reset_material = pending.input_kind == "material_supplement"
            if (
                pending.input_kind == "missing_structured_fact"
                and item.category == "local_transport"
                and state.application.local_transport.reimbursement_method
                == "undecided"
            ):
                reset_material = True
            if reset_material:
                payload["material_result"] = None
            payload.update(
                {
                    "calculation_policy_result": None,
                    "calculation_result": None,
                    "adjustment_status": "not_applicable",
                    "adjustment_confirmation": None,
                    "disposition": "active",
                    "last_changed_version": next_version,
                }
            )
        item_payloads.append(payload)

    state_payload = state.model_dump()
    state_payload.update(
        {
            "state_version": next_version,
            "status": "active",
            "application": application.model_dump(),
            "work_items": item_payloads,
            "pending_user_request": None,
        }
    )
    return SourceBackedAgentState.model_validate(state_payload)


def _record_adjustment_decisions(
    state: SourceBackedAgentState,
    response: SourceBackedUserResponse,
) -> SourceBackedAgentState:
    pending = state.pending_user_request
    assert pending is not None
    if response.input_updates:
        raise ValueError("核减确认请求不能同时修改申请数据")
    decisions = {
        item.work_item_id: item for item in response.adjustment_decisions
    }
    if set(decisions) != set(pending.target_work_item_ids):
        raise ValueError("核减回答必须完整且只能覆盖当前请求工作项")

    next_version = state.state_version + 1
    item_payloads = []
    for item in state.work_items:
        payload = item.model_dump()
        decision = decisions.get(item.work_item_id)
        if decision is not None:
            calculation = item.calculation_result
            if (
                calculation is None
                or calculation.status != "calculated_adjustment_proposed"
                or item.adjustment_status != "pending_confirmation"
            ):
                raise ValueError("核减决定没有对应当前待确认计算")
            if (
                decision.calculation_id != calculation.calculation_id
                or decision.proposed_adjustment_fen
                != calculation.proposed_adjustment_fen
            ):
                raise ValueError("核减决定与当前计算ID或金额不一致")
            if decision.accepted:
                confirmation = AdjustmentConfirmation(
                    work_item_id=item.work_item_id,
                    calculation_id=calculation.calculation_id,
                    proposed_adjustment_fen=decision.proposed_adjustment_fen,
                )
                payload.update(
                    {
                        "adjustment_status": "accepted",
                        "adjustment_confirmation": confirmation.model_dump(),
                        "disposition": "ready_for_draft",
                    }
                )
            else:
                payload.update(
                    {
                        "adjustment_status": "declined",
                        "adjustment_confirmation": None,
                        "disposition": "human_review",
                    }
                )
            payload["last_changed_version"] = next_version
        item_payloads.append(payload)

    state_payload = state.model_dump()
    next_status = derive_source_backed_package_status(
        item["disposition"] for item in item_payloads
    )
    state_payload.update(
        {
            "state_version": next_version,
            "status": next_status,
            "work_items": item_payloads,
            "pending_user_request": None,
        }
    )
    return SourceBackedAgentState.model_validate(state_payload)


def _validate_missing_fact_update(
    application: SourceBackedPrecheckApplication,
    update: SourceBackedWorkItemInputUpdate,
) -> None:
    if update.category == "transport":
        if not isinstance(update.replacement_expense, TransportExpenseInput):
            raise ValueError("交通事实更新必须提供交通工作项")
        old = application.transport
        new = update.replacement_expense
        if len(old.segments) != len(new.segments):
            raise ValueError("补列车类型时不能增删行程段")
        old_payload = old.model_dump()
        new_payload = new.model_dump()
        for old_segment, new_segment in zip(
            old_payload["segments"],
            new_payload["segments"],
            strict=True,
        ):
            old_type = old_segment.pop("train_service_type")
            new_type = new_segment.pop("train_service_type")
            if old_segment != new_segment:
                raise ValueError("补列车类型时不能修改其他交通事实")
            if old_type is None:
                if new_type is None:
                    raise ValueError("用户回答仍缺少列车类型")
            elif new_type != old_type:
                raise ValueError("不能修改已经确认的列车类型")
        if old_payload != new_payload:
            raise ValueError("补列车类型时不能修改交通工作项其他字段")
        return

    if update.category == "local_transport":
        if not isinstance(update.replacement_expense, LocalTransportExpenseInput):
            raise ValueError("市内交通事实更新必须提供市内交通工作项")
        old = application.local_transport
        new = update.replacement_expense
        if old.reimbursement_method == "undecided":
            if new.reimbursement_method == "undecided":
                raise ValueError("用户回答仍未选择市内交通报销方式")
            if (
                new.reimbursement_method == "daily_allowance"
                and new.covered_by_other_party_half_days is None
            ):
                raise ValueError("按天包干必须确认他方保障半天数")
            return
        if (
            old.reimbursement_method == "daily_allowance"
            and old.covered_by_other_party_half_days is None
        ):
            old_payload = old.model_dump()
            new_payload = new.model_dump()
            old_payload.pop("covered_by_other_party_half_days")
            new_half_days = new_payload.pop("covered_by_other_party_half_days")
            if old_payload != new_payload:
                raise ValueError("补他方保障半天数时不能修改其他市内交通事实")
            if new_half_days is None:
                raise ValueError("用户回答仍缺少他方保障半天数")
            return
    raise ValueError("当前工作项没有可由本请求补充的结构化事实")


def _application_field(category: str) -> str:
    return {
        "transport": "transport",
        "lodging": "lodging",
        "meals": "meals",
        "local_transport": "local_transport",
    }[category]
