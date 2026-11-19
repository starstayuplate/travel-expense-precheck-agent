"""Local zero-model demonstration of the RAG and Agent boundary."""

from collections import Counter
from collections.abc import Coroutine
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, TypeVar

from app.models.agentic_precheck_action import CandidateSelection
from app.models.agentic_precheck_runtime import AgenticPrecheckCaseData
from app.models.agentic_precheck_state import (
    AdjustmentConfirmationResponse,
    AgenticPrecheckState,
    PendingUserFactResponse,
    UserFactResponseItem,
)
from app.models.precheck_rag_agent_demo import (
    PrecheckAgentWholeTaskResult,
    PrecheckDemoCandidate,
    PrecheckDemoDecision,
    PrecheckDemoToolUsage,
    PrecheckDemoUserInteraction,
    PrecheckDemoWorkItemResult,
    PrecheckRagAgentDemoReport,
    PrecheckRagSingleQuestionResult,
)
from app.models.policy_lookup import PolicyLookupRequest
from app.models.precheck_draft import ConfirmedTripFacts
from app.services.agentic_precheck_draft_store import (
    InMemoryAgenticPrecheckDraftStore,
)
from app.services.agentic_precheck_execution import (
    AgenticPrecheckExecutionKernel,
)
from app.services.agentic_precheck_loop import (
    run_controlled_agentic_precheck_loop,
)
from app.services.policy_lookup_adapter import adapt_policy_lookup


T = TypeVar("T")
_DEMO_NOW = datetime(2026, 10, 22, 8, 0, tzinfo=timezone.utc)
_EXTERNAL_ACTIONS = {
    "lookup_policy",
    "check_materials",
    "calculate_reimbursement",
    "create_draft",
    "get_operation_status",
}


def run_precheck_no_io(coroutine: Coroutine[Any, Any, T]) -> T:
    """Drive the deliberately no-I/O controlled loop."""

    try:
        coroutine.send(None)
    except StopIteration as stopped:
        return stopped.value
    coroutine.close()
    raise RuntimeError("Precheck零模型演示不得等待外部异步I/O")


class UncontestedItemsFirstDecisionProvider:
    preference_order = (
        ("lookup_policy", ("ITEM-RAIL-01",)),
        ("check_materials", ("ITEM-RAIL-01",)),
        ("calculate_reimbursement", ("ITEM-RAIL-01",)),
        ("defer_work_item", ("ITEM-TAXI-01",)),
        ("lookup_policy", ("ITEM-HOTEL-01",)),
        ("check_materials", ("ITEM-HOTEL-01",)),
        ("lookup_policy", ("ITEM-MEAL-01",)),
        ("check_materials", ("ITEM-MEAL-01",)),
        (
            "request_user_input",
            ("ITEM-HOTEL-01", "ITEM-MEAL-01"),
        ),
        ("calculate_reimbursement", ("ITEM-MEAL-01",)),
        ("calculate_reimbursement", ("ITEM-HOTEL-01",)),
        (
            "create_draft",
            ("ITEM-HOTEL-01", "ITEM-MEAL-01", "ITEM-RAIL-01"),
        ),
    )

    def __call__(self, context):
        for desired_action, desired_targets in self.preference_order:
            candidate = next(
                (
                    item
                    for item in context.candidate_snapshot.candidates
                    if item.action_type == desired_action
                    and (
                        desired_action == "create_draft"
                        or item.target_work_item_ids == desired_targets
                    )
                ),
                None,
            )
            if candidate is None:
                continue
            return CandidateSelection(
                candidate_id=candidate.candidate_id,
                observed_state_version=context.state_version,
                reason_code=candidate.allowed_reason_codes[0],
            )
        raise RuntimeError("Precheck演示决策器没有找到预期的合法候选动作")


def load_precheck_demo_fixture(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("contract_version") != "precheck-agent-necessity-1":
        raise ValueError("Precheck演示夹具契约版本不兼容")
    if payload.get("data_classification") != (
        "fully_synthetic_development_fixture"
    ):
        raise ValueError("Precheck演示只允许使用完全合成的开发夹具")
    return (
        AgenticPrecheckCaseData.model_validate(payload["case_data"]),
        AgenticPrecheckState.model_validate(payload["initial_state"]),
        ConfirmedTripFacts.model_validate(payload["confirmed_trip_facts"]),
        payload["scripted_user_inputs"],
    )


def run_precheck_rag_single_question(
    case_data: AgenticPrecheckCaseData,
) -> PrecheckRagSingleQuestionResult:
    hotel = next(
        item
        for item in case_data.work_items
        if item.work_item_id == "ITEM-HOTEL-01"
    )
    result = adapt_policy_lookup(
        PolicyLookupRequest(
            task_id=case_data.task_id,
            rag_result=hotel.rag_result,
            metadata_records=hotel.metadata_records,
            semantically_supported_citations=(
                hotel.semantically_supported_citations
            ),
            as_of=case_data.as_of,
            require_material_rules=False,
            required_expense_categories=(),
        ),
        catalog=hotel.reviewed_catalog,
    )
    if (
        result.explanation_status != "answered"
        or result.answer_for_user is None
        or result.execution_status != "not_requested"
        or not result.supporting_citations
    ):
        raise RuntimeError("合成RAG单问没有得到可展示的受治理答案")
    return PrecheckRagSingleQuestionResult(
        question="武汉普通住宿费标准及指定酒店例外需要什么证明？",
        answer=result.answer_for_user,
        citations=result.supporting_citations,
    )


def collect_precheck_demo_decisions(
    results,
) -> tuple[PrecheckDemoDecision, ...]:
    decisions = []
    for result in results:
        for event in result.trace_events:
            selected = next(
                candidate
                for candidate in event.candidates
                if candidate.candidate_id == event.selected_candidate_id
            )
            decisions.append(
                PrecheckDemoDecision(
                    sequence=len(decisions) + 1,
                    state_version_before=event.state_version_before,
                    legal_candidates=tuple(
                        PrecheckDemoCandidate(
                            action_type=candidate.action_type,
                            target_work_item_ids=(
                                candidate.target_work_item_ids
                            ),
                        )
                        for candidate in event.candidates
                    ),
                    selected_action_type=selected.action_type,
                    selected_target_work_item_ids=(
                        selected.target_work_item_ids
                    ),
                    selected_reason_code=event.selected_reason_code,
                    guard_outcome=event.guard_outcome,
                    tool_executed=event.tool_executed,
                    state_version_after=event.state_version_after,
                )
            )
    return tuple(decisions)


def _tool_usage(
    decisions: tuple[PrecheckDemoDecision, ...],
) -> tuple[PrecheckDemoToolUsage, ...]:
    counts = Counter(
        decision.selected_action_type
        for decision in decisions
        if decision.tool_executed
        and decision.selected_action_type in _EXTERNAL_ACTIONS
    )
    return tuple(
        PrecheckDemoToolUsage(action_type=action_type, count=count)
        for action_type, count in sorted(counts.items())
    )


def _run_agent_whole_task(
    case_data: AgenticPrecheckCaseData,
    initial: AgenticPrecheckState,
    trip_facts: ConfirmedTripFacts,
    user_inputs: dict[str, Any],
) -> PrecheckAgentWholeTaskResult:
    provider = UncontestedItemsFirstDecisionProvider()
    draft_store = InMemoryAgenticPrecheckDraftStore(
        clock=lambda: _DEMO_NOW
    )
    kernel = AgenticPrecheckExecutionKernel(
        case_data=case_data,
        draft_port=draft_store,
        confirmed_trip_facts=trip_facts,
    )

    before_facts = run_precheck_no_io(
        run_controlled_agentic_precheck_loop(
            initial,
            decide=provider,
            kernel=kernel,
        )
    )
    fact_request = before_facts.state.pending_user_request
    if fact_request is None:
        raise RuntimeError("Agent演示没有生成预期的合并事实请求")
    fact_items = tuple(
        UserFactResponseItem.model_validate(item)
        for item in user_inputs["combined_fact_response"]
    )
    answered_facts = kernel.apply_combined_user_fact_response(
        before_facts.state,
        PendingUserFactResponse(
            request_id=fact_request.request_id,
            items=fact_items,
        ),
    ).state

    before_adjustment = run_precheck_no_io(
        run_controlled_agentic_precheck_loop(
            answered_facts,
            decide=provider,
            kernel=kernel,
        )
    )
    adjustment_request = (
        before_adjustment.state.pending_adjustment_confirmation
    )
    if adjustment_request is None:
        raise RuntimeError("Agent演示没有生成预期的住宿调减确认")
    scripted_adjustment = user_inputs["adjustment_confirmation"]
    if (
        adjustment_request.work_item_id
        != scripted_adjustment["work_item_id"]
        or adjustment_request.adjustment_amount_fen
        != scripted_adjustment["adjustment_amount_fen"]
    ):
        raise RuntimeError("Agent计算出的调减请求与模拟用户回答不匹配")
    answered_adjustment = kernel.apply_adjustment_confirmation_response(
        before_adjustment.state,
        AdjustmentConfirmationResponse(
            request_id=adjustment_request.request_id,
            accepted=scripted_adjustment["accepted"],
        ),
    ).state

    completed = run_precheck_no_io(
        run_controlled_agentic_precheck_loop(
            answered_adjustment,
            decide=provider,
            kernel=kernel,
        )
    )
    final_state = completed.state
    receipt = final_state.draft_receipt
    if (
        completed.loop_stop_reason != "business_terminal"
        or final_state.status != "completed"
        or receipt is None
        or draft_store.draft_count != 1
    ):
        raise RuntimeError("Agent整体任务演示没有安全完成")

    run_results = (before_facts, before_adjustment, completed)
    decisions = collect_precheck_demo_decisions(run_results)
    work_items = []
    for item in final_state.work_items:
        calculation = item.calculation_result
        included = item.disposition == "included_in_draft"
        work_items.append(
            PrecheckDemoWorkItemResult(
                work_item_id=item.work_item_id,
                expense_category=item.expense_category,
                disposition=item.disposition,
                confirmable_amount_fen=(
                    calculation.total_confirmable_amount_fen
                    if included and calculation is not None
                    else 0
                ),
                adjustment_amount_fen=(
                    calculation.total_adjustment_amount_fen
                    if included and calculation is not None
                    else 0
                ),
                risk_flags=item.risk_flags,
            )
        )

    return PrecheckAgentWholeTaskResult(
        decisions=decisions,
        user_interactions=(
            PrecheckDemoUserInteraction(
                sequence=1,
                interaction_type="combined_fact_response",
                target_work_item_ids=tuple(
                    item.work_item_id for item in fact_request.items
                ),
                supplied_fact_fields=tuple(
                    f"{item.work_item_id}.{item.field}"
                    for item in fact_items
                ),
            ),
            PrecheckDemoUserInteraction(
                sequence=2,
                interaction_type="adjustment_confirmation",
                target_work_item_ids=(
                    adjustment_request.work_item_id,
                ),
                adjustment_amount_fen=(
                    adjustment_request.adjustment_amount_fen
                ),
                accepted=scripted_adjustment["accepted"],
            ),
        ),
        tool_usage=_tool_usage(decisions),
        work_items=tuple(work_items),
        draft_id=receipt.draft_id,
        included_work_item_ids=receipt.included_work_item_ids,
        deferred_work_item_ids=receipt.deferred_work_item_ids,
        total_confirmable_amount_fen=(
            receipt.total_confirmable_amount_fen
        ),
        total_adjustment_amount_fen=(
            receipt.total_adjustment_amount_fen
        ),
    )


def run_precheck_rag_agent_demo(
    fixture_path: Path,
) -> PrecheckRagAgentDemoReport:
    case_data, initial, trip_facts, user_inputs = load_precheck_demo_fixture(
        fixture_path
    )
    return PrecheckRagAgentDemoReport(
        rag=run_precheck_rag_single_question(case_data),
        agent=_run_agent_whole_task(
            case_data,
            initial,
            trip_facts,
            user_inputs,
        ),
    )


def _money(amount_fen: int) -> str:
    return f"{amount_fen}分（{amount_fen / 100:.2f}元）"


def render_precheck_rag_agent_demo(
    report: PrecheckRagAgentDemoReport,
) -> str:
    lines = [
        "PRECHECK-AGENT-01：RAG 单问与 Agent 整体任务",
        "数据：完全合成，仅用于本地教学演示",
        "",
        "维度 | RAG 单问 | Agent 整体任务",
        "--- | --- | ---",
        "目标 | 回答一个住宿制度问题 | 处理四个费用工作项并形成预审草稿",
        "持续状态 | 0 个工作项 | 4 个工作项",
        "用户交互 | 回答后结束 | 合并事实询问 + 住宿核减确认",
        "最终产物 | 带引用的制度答案 | 含暂缓项的模拟预审草稿",
        "",
        "[RAG 单问]",
        f"问题：{report.rag.question}",
        f"答案：{report.rag.answer}",
        f"引用：{len(report.rag.citations)} 条；回答后结束。",
        "",
        "[Agent 整体任务]",
        f"计划：{report.agent.plan_name}",
        f"决策轮数：{len(report.agent.decisions)}",
        f"用户交互：{len(report.agent.user_interactions)} 次",
        f"草稿可确认总额：{_money(report.agent.total_confirmable_amount_fen)}",
        f"草稿拟核减总额：{_money(report.agent.total_adjustment_amount_fen)}",
        "工作项：",
    ]
    for item in report.agent.work_items:
        lines.append(
            "- "
            f"{item.work_item_id}: {item.disposition}, "
            f"可确认={_money(item.confirmable_amount_fen)}, "
            f"拟核减={_money(item.adjustment_amount_fen)}"
        )
    lines.extend(("", "Agent 决策轨迹："))
    for decision in report.agent.decisions:
        targets = ",".join(decision.selected_target_work_item_ids) or "任务级"
        lines.append(
            f"- #{decision.sequence}: "
            f"{len(decision.legal_candidates)}个合法候选 -> "
            f"{decision.selected_action_type}({targets}); "
            f"reason={decision.selected_reason_code}; "
            f"guard={decision.guard_outcome}"
        )
    lines.extend(
        (
            "",
            "Agent证据：Trace中存在多个合法候选，选择会改变处理顺序。",
            "边界结论：RAG 提供制度证据；Agent 在受控候选中推进跨工作项任务。",
            "正式提交：未执行；付款：未执行。",
        )
    )
    return "\n".join(lines)
