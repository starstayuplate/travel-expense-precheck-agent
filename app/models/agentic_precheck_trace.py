"""Bounded decision context, budgets, and safe traces for PRECHECK-AGENT-01."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.agentic_precheck_action import (
    AgenticActionType,
    AgenticSelectionReason,
    CandidateActionSet,
)
from app.models.agentic_precheck_state import (
    AgenticPrecheckState,
    AgenticTaskStatus,
    AgenticTaskPreferences,
    WorkItemAdjustmentStatus,
    WorkItemCalculationStatus,
    WorkItemDisposition,
    WorkItemMaterialStatus,
    WorkItemPolicyStatus,
    WorkItemRiskFlag,
)
from app.models.reimbursement_calculation import ExpenseCategory


AgenticGuardOutcome = Literal[
    "allowed",
    "stale_state",
    "unknown_candidate",
    "invalid_reason",
]
AgenticLoopStopReason = Literal[
    "awaiting_user_input",
    "business_terminal",
    "decision_limit",
    "tool_execution_limit",
    "rejection_limit",
    "user_interaction_limit",
    "policy_lookup_limit",
    "draft_creation_limit",
    "status_lookup_limit",
    "no_legal_actions",
]


class AgenticPrecheckLoopBudget(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_decisions: int = Field(default=32, ge=1, le=200)
    max_tool_executions: int = Field(default=20, ge=1, le=100)
    max_rejected_selections: int = Field(default=3, ge=1, le=20)
    max_user_interactions: int = Field(default=2, ge=1, le=10)
    max_policy_lookups_per_item: int = Field(default=1, ge=1, le=5)
    max_draft_creations: int = Field(default=1, ge=1, le=5)
    max_status_lookups: int = Field(default=3, ge=1, le=20)


class AgenticWorkItemDecisionSummary(BaseModel):
    """Status-only view; no raw notes, answers, citations, or amounts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    work_item_id: str
    expense_category: ExpenseCategory
    policy_status: WorkItemPolicyStatus
    material_status: WorkItemMaterialStatus
    calculation_status: WorkItemCalculationStatus
    adjustment_status: WorkItemAdjustmentStatus
    disposition: WorkItemDisposition
    pending_fact_count: int = Field(ge=0)
    risk_flags: tuple[WorkItemRiskFlag, ...] = ()
    remaining_policy_lookups: int = Field(ge=0)


class AgenticPrecheckDecisionContext(BaseModel):
    """The complete program-owned input exposed to one Agent decision."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    objective_code: Literal["prepare_submission_ready_travel_draft"] = (
        "prepare_submission_ready_travel_draft"
    )
    task_status: AgenticTaskStatus
    state_version: int = Field(ge=1)
    decision_round: int = Field(ge=1)
    preferences: AgenticTaskPreferences
    work_items: tuple[AgenticWorkItemDecisionSummary, ...] = Field(
        min_length=1
    )
    candidate_snapshot: CandidateActionSet
    remaining_decisions: int = Field(ge=0)
    remaining_tool_executions: int = Field(ge=0)
    remaining_rejected_selections: int = Field(ge=0)
    remaining_user_interactions: int = Field(ge=0)
    remaining_draft_creations: int = Field(ge=0)
    remaining_status_lookups: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_snapshot(self) -> Self:
        if (
            self.candidate_snapshot.task_id != self.task_id
            or self.candidate_snapshot.state_version != self.state_version
        ):
            raise ValueError("决策上下文候选集合不属于当前任务状态")
        if not self.candidate_snapshot.candidates:
            raise ValueError("没有合法候选时不能请求Agent决策")
        ids = [item.work_item_id for item in self.work_items]
        if len(set(ids)) != len(ids):
            raise ValueError("决策上下文工作项摘要不能重复")
        return self


class AgenticTraceCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    candidate_id: str
    action_type: AgenticActionType
    target_work_item_ids: tuple[str, ...] = ()


class AgenticPrecheckTraceEvent(BaseModel):
    """One safe decision audit event without raw business content."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sequence: int = Field(ge=1)
    state_version_before: int = Field(ge=1)
    candidates: tuple[AgenticTraceCandidate, ...] = Field(min_length=1)
    selected_candidate_id: str
    selected_reason_code: AgenticSelectionReason
    guard_outcome: AgenticGuardOutcome
    action_applied: bool
    tool_executed: bool
    state_version_after: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_event(self) -> Self:
        candidate_ids = [item.candidate_id for item in self.candidates]
        if len(set(candidate_ids)) != len(candidate_ids):
            raise ValueError("Trace中的候选动作不能重复")
        if self.guard_outcome == "allowed":
            if self.selected_candidate_id not in candidate_ids:
                raise ValueError("Guard允许的选择必须属于当轮候选集合")
            if not self.action_applied:
                raise ValueError("Guard允许的选择必须应用对应动作")
        elif self.action_applied:
            raise ValueError("Guard拒绝的选择不能应用动作")
        if self.tool_executed and not self.action_applied:
            raise ValueError("实际工具执行必须对应已应用动作")
        if self.state_version_after < self.state_version_before:
            raise ValueError("Trace状态版本不能回退")
        return self


class WorkItemPolicyLookupUsage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    work_item_id: str
    count: int = Field(ge=0)


class AgenticPrecheckLoopUsage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    decision_rounds: int = Field(ge=0)
    tool_executions: int = Field(ge=0)
    rejected_selections: int = Field(ge=0)
    user_interactions: int = Field(ge=0)
    draft_creations: int = Field(ge=0)
    status_lookups: int = Field(ge=0)
    policy_lookups: tuple[WorkItemPolicyLookupUsage, ...] = ()

    @model_validator(mode="after")
    def validate_unique_work_items(self) -> Self:
        ids = [item.work_item_id for item in self.policy_lookups]
        if len(set(ids)) != len(ids):
            raise ValueError("制度查询使用量不能重复记录工作项")
        return self


class ControlledAgenticPrecheckRunResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    state: AgenticPrecheckState
    loop_stop_reason: AgenticLoopStopReason
    usage: AgenticPrecheckLoopUsage
    trace_events: tuple[AgenticPrecheckTraceEvent, ...] = ()

    @model_validator(mode="after")
    def validate_trace(self) -> Self:
        if self.usage.decision_rounds != len(self.trace_events):
            raise ValueError("决策轮数必须与Trace事件数量一致")
        if tuple(event.sequence for event in self.trace_events) != tuple(
            range(1, len(self.trace_events) + 1)
        ):
            raise ValueError("Trace事件序号必须从1开始连续递增")
        if (
            self.trace_events
            and self.trace_events[-1].state_version_after
            != self.state.state_version
        ):
            raise ValueError("最终Trace状态版本必须与运行结果一致")
        return self
