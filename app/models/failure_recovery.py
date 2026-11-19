"""Precheck: typed state for deterministic operation recovery.

The production Agent currently exposes read-only RAG tools.  These models are
an isolated teaching contract for exploring how a future side-effecting tool
must recover without allowing an LLM to decide whether a retry is safe.
"""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


RecoveryToolName = Literal[
    "policy_lookup",
    "create_expense_draft",
    "submit_expense",
]
OperationRisk = Literal[
    "read_only",
    "idempotent_write",
    "non_idempotent_write",
]
RecoveryPhase = Literal[
    "ready",
    "checking_status",
    "ready_to_retry",
    "awaiting_human",
    "completed",
    "failed",
]
RecoveryActionName = Literal[
    "execute",
    "check_status",
    "await_human",
    "stop",
]
ExecutionOutcome = Literal[
    "succeeded",
    "timeout",
    "service_unavailable",
]
StatusOutcome = Literal[
    "completed",
    "not_started",
    "in_progress",
    "unknown",
]
HumanResolution = Literal[
    "confirmed_completed",
    "confirmed_not_started",
    "abort",
]
RECOVERY_CHECKPOINT_SCHEMA_VERSION = "1.0"


TOOL_RISK: dict[RecoveryToolName, OperationRisk] = {
    "policy_lookup": "read_only",
    "create_expense_draft": "idempotent_write",
    "submit_expense": "non_idempotent_write",
}


class RecoverableOperation(BaseModel):
    """Operation identity without saving its possibly sensitive payload."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool_name: RecoveryToolName
    operation_id: str = Field(
        min_length=8,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    risk: OperationRisk

    @model_validator(mode="after")
    def validate_program_owned_risk(self) -> Self:
        if self.risk != TOOL_RISK[self.tool_name]:
            raise ValueError("工具风险必须使用程序内置映射")
        return self


class RecoveryEvent(BaseModel):
    """Sanitized audit event; task text and tool payload are deliberately absent."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sequence: int = Field(ge=1)
    event_type: Literal[
        "execution_recorded",
        "status_recorded",
        "human_resolution_recorded",
        "candidate_blocked",
    ]
    outcome: str = Field(min_length=1, max_length=64)
    execution_attempts: int = Field(ge=0)
    status_checks: int = Field(ge=0)


class FailureRecoveryState(BaseModel):
    """Checkpointable state for one externally identifiable operation."""

    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    operation: RecoverableOperation
    phase: RecoveryPhase = "ready"
    execution_attempts: int = Field(default=0, ge=0)
    status_checks: int = Field(default=0, ge=0)
    max_execution_attempts: int = Field(default=2, ge=1, le=3)
    max_status_checks: int = Field(default=2, ge=1, le=3)
    result: str | None = Field(default=None, max_length=4000)
    last_error: Literal[
        "timeout",
        "service_unavailable",
        "status_unknown",
        "status_in_progress",
        "human_aborted",
    ] | None = None
    human_reason: str | None = Field(default=None, max_length=300)
    events: list[RecoveryEvent] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_state_contract(self) -> Self:
        if self.execution_attempts > self.max_execution_attempts:
            raise ValueError("执行尝试次数不能超过上限")
        if self.status_checks > self.max_status_checks:
            raise ValueError("状态回查次数不能超过上限")

        if self.phase == "completed" and not self.result:
            raise ValueError("完成状态必须保留结果或人工确认回执")
        if self.phase != "completed" and self.result is not None:
            raise ValueError("非完成状态不能提前保存结果")

        if self.phase == "awaiting_human" and not self.human_reason:
            raise ValueError("等待人工时必须说明原因")
        if self.phase != "awaiting_human" and self.human_reason is not None:
            raise ValueError("非等待人工状态不能保留人工原因")

        expected = list(range(1, len(self.events) + 1))
        if [event.sequence for event in self.events] != expected:
            raise ValueError("恢复事件序号必须连续")
        return self


class RecoveryDecision(BaseModel):
    """A candidate decision that still has to pass the program guard."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action: RecoveryActionName
    reason_code: str = Field(min_length=1, max_length=64)


class ExecutionObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    outcome: ExecutionOutcome
    result: str | None = Field(default=None, max_length=4000)

    @model_validator(mode="after")
    def validate_result(self) -> Self:
        if (self.outcome == "succeeded") != (self.result is not None):
            raise ValueError("只有成功执行可以携带结果")
        return self


class StatusObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    outcome: StatusOutcome
    result: str | None = Field(default=None, max_length=4000)

    @model_validator(mode="after")
    def validate_result(self) -> Self:
        if (self.outcome == "completed") != (self.result is not None):
            raise ValueError("只有已完成状态可以携带结果")
        return self


class FailureRecoveryCheckpoint(BaseModel):
    """Versioned envelope so an incompatible recovery state fails closed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = RECOVERY_CHECKPOINT_SCHEMA_VERSION
    state: FailureRecoveryState

