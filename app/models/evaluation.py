from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)
from typing import Literal, Self


StopReason = Literal[
    "completed",
    "tool_failed",
    "step_limit",
    "decision_limit",
    "timeout",
    "permission_denied",
    "awaiting_user_input",
]


class ScenarioExpectation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    completed: bool
    stop_reason: StopReason
    selected_tools: list[str]


class ScenarioExecution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    completed: bool
    stop_reason: StopReason
    selected_tools: list[str]
    decision_rounds: int = Field(ge=0)
    latency_ms: float = Field(ge=0)
    report_passed: bool
    tool_attempts: int = Field(ge=0)


class CaseEvaluationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    passed: bool
    completed: bool
    correct_tool_decisions: int = Field(ge=0)
    total_tool_decisions: int = Field(ge=0)
    decision_rounds: int = Field(ge=0)
    latency_ms: float = Field(ge=0)
    stop_reason: StopReason | None = None
    tool_attempts: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_tool_counts(self) -> Self:
        if (
            self.correct_tool_decisions
            > self.total_tool_decisions
        ):
            raise ValueError(
                "正确工具决策数不能超过工具决策总数"
            )
        return self


class EvaluationMetrics(BaseModel):
    designed_cases: int = Field(ge=1)
    execution_coverage: float = Field(ge=0, le=1)

    total_cases: int = Field(ge=1)
    passed_cases: int = Field(ge=0)
    scenario_pass_rate: float = Field(ge=0, le=1)

    completed_cases: int = Field(ge=0)
    task_completion_rate: float = Field(ge=0, le=1)

    correct_tool_decisions: int = Field(ge=0)
    total_tool_decisions: int = Field(ge=0)
    tool_selection_accuracy: float = Field(ge=0, le=1)

    average_decision_rounds: float = Field(ge=0)
    average_latency_ms: float = Field(ge=0)
