"""Precheck result contracts for the fair fixed-Workflow baseline."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.travel_precheck_loop import PrecheckLoopTraceEvent
from app.models.travel_precheck_state import TravelPrecheckState


FixedWorkflowStopReason = Literal[
    "business_terminal",
    "awaiting_user_input",
    "tool_step_limit",
]


class FixedWorkflowBudget(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_tool_executions: int = Field(default=6, ge=1, le=20)


class FixedPrecheckRunResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    state: TravelPrecheckState
    workflow_stop_reason: FixedWorkflowStopReason
    decision_requests: Literal[0] = 0
    tool_executions: int = Field(ge=0)
    trace_events: tuple[PrecheckLoopTraceEvent, ...] = ()

    @model_validator(mode="after")
    def validate_trace(self) -> Self:
        expected = list(range(1, len(self.trace_events) + 1))
        actual = [event.sequence for event in self.trace_events]
        if actual != expected:
            raise ValueError("Workflow Trace序号必须连续")
        if self.tool_executions != len(self.trace_events):
            raise ValueError("Workflow工具次数必须与Trace一致")
        if any(
            not event.tool_executed
            or event.guard_outcome != "allowed"
            for event in self.trace_events
        ):
            raise ValueError("固定Workflow不应产生被拒绝的计划动作")
        return self
