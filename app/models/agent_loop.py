from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from app.models.evaluation import StopReason
from app.models.agent_trace import AgentTraceEvent
from app.models.context_summary import TaskContextSummary
from app.models.rag_tool import Citation
from app.models.tool_action import ToolAction
from app.models.tool_observation import ToolObservation


BusinessFinding = Literal[
    "answered",
    "insufficient_evidence",
    "conflict_needs_review",
    "unresolved",
    "unknown",
]


class RemainingBudget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision_rounds: int = Field(ge=0)
    tool_attempts: int = Field(ge=0)
    time_seconds: float = Field(ge=0)


class AgentLoopState(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    task: str = Field(min_length=1)
    context: list[str]
    pending_action: ToolAction | None
    observations: list[ToolObservation]
    citations: list[Citation]
    business_finding: BusinessFinding | None
    stop_reason: StopReason | None
    decision_rounds: int = Field(ge=0)
    tool_attempts: int = Field(ge=0)
    remaining_budget: RemainingBudget
    awaiting_user_input: bool
    trace_events: list[AgentTraceEvent] = Field(default_factory=list)
    resolved_task: str | None = Field(default=None, min_length=1)
    task_constraints: tuple[str, ...] = ()
    pending_user_fields: tuple[str, ...] = ()
    allowed_document_ids: tuple[str, ...] | None = None
    context_summary: TaskContextSummary | None = None

    @model_validator(mode="after")
    def validate_stopped_state(self) -> Self:
        if (
            self.stop_reason is not None
            and self.pending_action is not None
        ):
            raise ValueError("已停止状态不能保留待执行动作")

        return self

    @model_validator(mode="after")
    def validate_user_waiting_state(self) -> Self:
        has_waiting_reason = (
            self.stop_reason == "awaiting_user_input"
        )

        if has_waiting_reason != self.awaiting_user_input:
            raise ValueError(
                "awaiting_user_input必须与等待用户的停止原因一致"
            )

        return self

    @model_validator(mode="after")
    def validate_trace_sequence(self) -> Self:
        expected = list(range(1, len(self.trace_events) + 1))
        actual = [event.sequence for event in self.trace_events]
        if actual != expected:
            raise ValueError("Trace序号必须从1开始连续递增")
        return self

    @model_validator(mode="after")
    def validate_control_collections(self) -> Self:
        if len(set(self.allowed_document_ids or ())) != len(
            self.allowed_document_ids or ()
        ):
            raise ValueError("允许文档ID不能重复")
        if len(set(self.pending_user_fields)) != len(
            self.pending_user_fields
        ):
            raise ValueError("待补充字段不能重复")
        return self
