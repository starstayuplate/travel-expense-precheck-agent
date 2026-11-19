"""Precheck contracts for a bounded controlled-Agent loop."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.travel_precheck_state import (
    PrecheckGoal,
    PrecheckPhase,
    TravelPrecheckState,
)


SafePrecheckToolName = Literal[
    "policy_lookup",
    "check_materials",
    "calculate_reimbursement",
    "create_draft",
    "get_operation_status",
    "unapproved_tool",
]
LoopGuardOutcome = Literal[
    "allowed",
    "permission_denied",
    "invalid_arguments",
    "awaiting_user_input",
    "task_stopped",
    "prerequisite_missing",
    "action_not_allowed",
    "status_lookup_required",
]
PrecheckLoopStopReason = Literal[
    "business_terminal",
    "awaiting_user_input",
    "decision_limit",
    "tool_step_limit",
    "rejection_limit",
]


class PrecheckLoopBudget(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_decisions: int = Field(default=8, ge=1, le=20)
    max_tool_executions: int = Field(default=6, ge=1, le=20)
    max_rejected_candidates: int = Field(default=2, ge=1, le=10)


class PrecheckDecisionContext(BaseModel):
    """Sanitized state summary exposed to a candidate decision provider."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    goal: PrecheckGoal
    phase: PrecheckPhase
    state_version: int = Field(ge=1)
    decision_round: int = Field(ge=1)
    remaining_decisions: int = Field(ge=0)
    remaining_tool_executions: int = Field(ge=0)
    policy_execution_status: str | None = None
    material_status: str | None = None
    adjustment_required: bool = False
    adjustment_confirmed: bool = False
    has_operation_id: bool = False
    create_response_timed_out: bool = False
    operation_status: str | None = None
    pending_user_fields: tuple[str, ...] = ()
    available_tools: tuple[SafePrecheckToolName, ...] = (
        "policy_lookup",
        "check_materials",
        "calculate_reimbursement",
        "create_draft",
        "get_operation_status",
    )


class PrecheckLoopTraceEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sequence: int = Field(ge=1)
    tool_name: SafePrecheckToolName
    guard_outcome: LoopGuardOutcome
    tool_executed: bool
    phase_before: PrecheckPhase
    phase_after: PrecheckPhase
    state_version_before: int = Field(ge=1)
    state_version_after: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_execution(self) -> Self:
        if self.tool_executed != (self.guard_outcome == "allowed"):
            raise ValueError("工具执行标记必须与守卫结果一致")
        if self.state_version_after < self.state_version_before:
            raise ValueError("状态版本不能倒退")
        return self


class ControlledPrecheckRunResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    state: TravelPrecheckState
    loop_stop_reason: PrecheckLoopStopReason
    decision_rounds: int = Field(ge=0)
    tool_executions: int = Field(ge=0)
    rejected_candidates: int = Field(ge=0)
    trace_events: tuple[PrecheckLoopTraceEvent, ...] = ()

    @model_validator(mode="after")
    def validate_trace(self) -> Self:
        expected = list(range(1, len(self.trace_events) + 1))
        actual = [event.sequence for event in self.trace_events]
        if actual != expected:
            raise ValueError("Agent Trace序号必须连续")
        if self.decision_rounds != len(self.trace_events):
            raise ValueError("决策次数必须与Trace数量一致")
        executed = sum(event.tool_executed for event in self.trace_events)
        if self.tool_executions != executed:
            raise ValueError("工具执行次数必须与Trace一致")
        rejected = sum(
            event.guard_outcome != "allowed"
            for event in self.trace_events
        )
        if self.rejected_candidates != rejected:
            raise ValueError("拒绝候选次数必须与Trace一致")
        return self
