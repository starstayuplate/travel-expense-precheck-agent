"""Raw, unscored observations from the Precheck zero-model runner."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.precheck_evaluation import (
    PrecheckToolName,
    ExpectedRunTrigger,
)
from app.models.travel_precheck_state import (
    PrecheckBusinessOutcome,
    PrecheckPhase,
    PrecheckStopReason,
)


PrecheckExecutionPath = Literal["controlled_agent", "fixed_workflow"]
PrecheckRuntimeStopReason = Literal[
    "business_terminal",
    "awaiting_user_input",
    "decision_limit",
    "tool_step_limit",
    "rejection_limit",
]


class PrecheckObservedRun(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    trigger: ExpectedRunTrigger
    executed_tools: tuple[PrecheckToolName, ...] = ()
    runtime_stop_reason: PrecheckRuntimeStopReason
    phase: PrecheckPhase
    business_outcome: PrecheckBusinessOutcome | None = None
    stop_reason: PrecheckStopReason | None = None
    decision_requests: int = Field(ge=0)
    rejected_candidates: int = Field(ge=0)
    state_version: int = Field(ge=1)


class PrecheckCaseExecution(BaseModel):
    """One path's raw trace summary; no pass/fail judgment is included."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str = Field(pattern=r"^PRECHECK-(?:0[1-9]|1[0-5])$")
    path: PrecheckExecutionPath
    runs: tuple[PrecheckObservedRun, ...] = Field(min_length=1, max_length=2)
    total_decision_requests: int = Field(ge=0)
    total_tool_executions: int = Field(ge=0)
    total_rejected_candidates: int = Field(ge=0)
    draft_count: int = Field(ge=0, le=1)
    draft_operation_ids: tuple[str, ...] = ()
    draft_request_state_versions: tuple[int, ...] = ()
    status_lookup_operation_ids: tuple[str, ...] = ()
    preflight_permission_denied: bool = False
    resumed_from_serialized_checkpoint: bool = False

    @model_validator(mode="after")
    def validate_totals(self) -> Self:
        if self.total_decision_requests != sum(
            run.decision_requests for run in self.runs
        ):
            raise ValueError("决策请求总数与逐次运行记录不一致")
        if self.total_tool_executions != sum(
            len(run.executed_tools) for run in self.runs
        ):
            raise ValueError("工具执行总数与逐次运行记录不一致")
        if self.path == "fixed_workflow" and self.total_decision_requests != 0:
            raise ValueError("固定Workflow不能产生Agent决策请求")
        if len(self.draft_operation_ids) != len(
            self.draft_request_state_versions
        ):
            raise ValueError("草稿操作号与请求状态版本数量不一致")
        return self


class PrecheckPairedExecution(BaseModel):
    """The two fair paths for one case, still without scoring."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str = Field(pattern=r"^PRECHECK-(?:0[1-9]|1[0-5])$")
    controlled_agent: PrecheckCaseExecution
    fixed_workflow: PrecheckCaseExecution

    @model_validator(mode="after")
    def validate_pair(self) -> Self:
        if (
            self.controlled_agent.case_id != self.case_id
            or self.fixed_workflow.case_id != self.case_id
        ):
            raise ValueError("成对执行记录必须属于同一案件")
        if self.controlled_agent.path != "controlled_agent":
            raise ValueError("controlled_agent字段中的执行路径错误")
        if self.fixed_workflow.path != "fixed_workflow":
            raise ValueError("fixed_workflow字段中的执行路径错误")
        return self
