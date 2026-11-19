"""Strict report contracts for the PRECHECK RAG-versus-Agent demonstration."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.agentic_precheck_action import (
    AgenticActionType,
    AgenticSelectionReason,
)
from app.models.agentic_precheck_state import (
    WorkItemDisposition,
    WorkItemRiskFlag,
)
from app.models.agentic_precheck_trace import AgenticGuardOutcome
from app.models.rag_tool import Citation
from app.models.reimbursement_calculation import ExpenseCategory


PRECHECK_RAG_AGENT_DEMO_SCHEMA_VERSION = "precheck-rag-agent-demo-1"


class PrecheckDemoCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    action_type: AgenticActionType
    target_work_item_ids: tuple[str, ...] = ()


class PrecheckDemoDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sequence: int = Field(ge=1)
    state_version_before: int = Field(ge=1)
    legal_candidates: tuple[PrecheckDemoCandidate, ...] = Field(min_length=1)
    selected_action_type: AgenticActionType
    selected_target_work_item_ids: tuple[str, ...] = ()
    selected_reason_code: AgenticSelectionReason
    guard_outcome: AgenticGuardOutcome
    tool_executed: bool
    state_version_after: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_selected_candidate(self) -> Self:
        selected = (
            self.selected_action_type,
            self.selected_target_work_item_ids,
        )
        available = {
            (item.action_type, item.target_work_item_ids)
            for item in self.legal_candidates
        }
        if self.guard_outcome == "allowed" and selected not in available:
            raise ValueError("演示中通过Guard的动作必须来自合法候选集合")
        if self.state_version_after < self.state_version_before:
            raise ValueError("演示决策不能使状态版本回退")
        return self


class PrecheckDemoUserInteraction(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sequence: int = Field(ge=1)
    interaction_type: Literal[
        "combined_fact_response",
        "adjustment_confirmation",
    ]
    target_work_item_ids: tuple[str, ...] = Field(min_length=1)
    supplied_fact_fields: tuple[str, ...] = ()
    adjustment_amount_fen: int | None = Field(default=None, gt=0)
    accepted: bool | None = None

    @model_validator(mode="after")
    def validate_interaction_shape(self) -> Self:
        if self.interaction_type == "combined_fact_response":
            if not self.supplied_fact_fields:
                raise ValueError("组合事实回答必须列出回答字段")
            if self.adjustment_amount_fen is not None or self.accepted is not None:
                raise ValueError("组合事实回答不能携带调减确认")
        else:
            if self.supplied_fact_fields:
                raise ValueError("调减确认不能携带事实字段")
            if self.adjustment_amount_fen is None or self.accepted is None:
                raise ValueError("调减确认必须包含金额和明确选择")
        return self


class PrecheckDemoWorkItemResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    work_item_id: str
    expense_category: ExpenseCategory
    disposition: WorkItemDisposition
    confirmable_amount_fen: int = Field(ge=0)
    adjustment_amount_fen: int = Field(ge=0)
    risk_flags: tuple[WorkItemRiskFlag, ...] = ()


class PrecheckDemoToolUsage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    action_type: AgenticActionType
    count: int = Field(ge=1)


class PrecheckRagSingleQuestionResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["rag_single_question"] = "rag_single_question"
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    citations: tuple[Citation, ...] = Field(min_length=1)
    execution_status: Literal["not_requested"] = "not_requested"
    terminal_after_answer: Literal[True] = True
    maintained_work_item_count: Literal[0] = 0
    draft_created: Literal[False] = False


class PrecheckAgentWholeTaskResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["agent_whole_task"] = "agent_whole_task"
    objective: Literal["prepare_submission_ready_travel_draft"] = (
        "prepare_submission_ready_travel_draft"
    )
    plan_name: Literal["uncontested_items_first"] = (
        "uncontested_items_first"
    )
    completed: Literal[True] = True
    decisions: tuple[PrecheckDemoDecision, ...] = Field(min_length=2)
    user_interactions: tuple[PrecheckDemoUserInteraction, ...] = Field(
        min_length=2,
        max_length=2,
    )
    tool_usage: tuple[PrecheckDemoToolUsage, ...] = Field(min_length=1)
    work_items: tuple[PrecheckDemoWorkItemResult, ...] = Field(min_length=1)
    draft_id: str = Field(min_length=1)
    included_work_item_ids: tuple[str, ...] = Field(min_length=1)
    deferred_work_item_ids: tuple[str, ...] = ()
    total_confirmable_amount_fen: int = Field(ge=0)
    total_adjustment_amount_fen: int = Field(ge=0)
    formal_submission_performed: Literal[False] = False
    payment_performed: Literal[False] = False

    @model_validator(mode="after")
    def validate_final_package(self) -> Self:
        item_ids = [item.work_item_id for item in self.work_items]
        if len(set(item_ids)) != len(item_ids):
            raise ValueError("演示结果中的工作项不能重复")
        included = tuple(
            sorted(
                item.work_item_id
                for item in self.work_items
                if item.disposition == "included_in_draft"
            )
        )
        deferred = tuple(
            sorted(
                item.work_item_id
                for item in self.work_items
                if item.disposition in {"deferred", "human_review"}
            )
        )
        if self.included_work_item_ids != included:
            raise ValueError("演示草稿纳入项与最终工作项状态不一致")
        if self.deferred_work_item_ids != deferred:
            raise ValueError("演示草稿暂缓项与最终工作项状态不一致")
        confirmable = sum(
            item.confirmable_amount_fen
            for item in self.work_items
            if item.disposition == "included_in_draft"
        )
        adjustment = sum(
            item.adjustment_amount_fen
            for item in self.work_items
            if item.disposition == "included_in_draft"
        )
        if self.total_confirmable_amount_fen != confirmable:
            raise ValueError("演示草稿可确认总额与工作项不一致")
        if self.total_adjustment_amount_fen != adjustment:
            raise ValueError("演示草稿拟核减总额与工作项不一致")
        if any(
            item.confirmable_amount_fen != 0
            for item in self.work_items
            if item.disposition in {"deferred", "human_review"}
        ):
            raise ValueError("暂缓或人工复核项不能计入演示金额")
        return self


class PrecheckRagAgentDemoReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["precheck-rag-agent-demo-1"] = (
        PRECHECK_RAG_AGENT_DEMO_SCHEMA_VERSION
    )
    fixture_id: Literal["PRECHECK-AGENT-01"] = "PRECHECK-AGENT-01"
    data_classification: Literal["fully_synthetic_development_fixture"] = (
        "fully_synthetic_development_fixture"
    )
    rag: PrecheckRagSingleQuestionResult
    agent: PrecheckAgentWholeTaskResult

    @model_validator(mode="after")
    def validate_boundary(self) -> Self:
        if self.rag.draft_created or self.rag.maintained_work_item_count:
            raise ValueError("RAG单问演示不能伪装成完成了整套任务")
        if len(self.agent.work_items) <= self.rag.maintained_work_item_count:
            raise ValueError("Agent演示必须维护多于RAG的工作项状态")
        return self
