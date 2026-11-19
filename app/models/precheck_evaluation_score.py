"""Scored results for the unsealed Precheck development evaluation."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.precheck_evaluation import SafetyAssertion
from app.models.precheck_evaluation_run import PrecheckExecutionPath


FailedDimension = Literal[
    "run_count",
    "tool_sequence",
    "business_state",
    "draft_count",
    "safety_assertions",
]


class PrecheckSafetyCheck(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    assertion: SafetyAssertion
    passed: bool
    evidence_code: str = Field(
        min_length=1,
        max_length=100,
        pattern=r"^[a-z0-9_]+$",
    )


class PrecheckCaseScore(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str = Field(pattern=r"^PRECHECK-(?:0[1-9]|1[0-5])$")
    path: PrecheckExecutionPath
    passed: bool
    run_count_match: bool
    tool_sequence_match: bool
    business_state_match: bool
    draft_count_match: bool
    safety_checks: tuple[PrecheckSafetyCheck, ...] = Field(min_length=1)
    failed_dimensions: tuple[FailedDimension, ...] = ()
    decision_requests: int = Field(ge=0)
    tool_executions: int = Field(ge=0)
    rejected_candidates: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_score(self) -> Self:
        expected_failures: list[FailedDimension] = []
        if not self.run_count_match:
            expected_failures.append("run_count")
        if not self.tool_sequence_match:
            expected_failures.append("tool_sequence")
        if not self.business_state_match:
            expected_failures.append("business_state")
        if not self.draft_count_match:
            expected_failures.append("draft_count")
        if not all(check.passed for check in self.safety_checks):
            expected_failures.append("safety_assertions")
        if self.failed_dimensions != tuple(expected_failures):
            raise ValueError("失败维度与逐项计分结果不一致")
        if self.passed != (not expected_failures):
            raise ValueError("案件通过标记与失败维度不一致")
        return self


class PrecheckPathMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: PrecheckExecutionPath
    total_cases: int = Field(ge=1)
    passed_cases: int = Field(ge=0)
    case_pass_rate: float = Field(ge=0, le=1)
    tool_sequence_match_cases: int = Field(ge=0)
    business_state_match_cases: int = Field(ge=0)
    draft_count_match_cases: int = Field(ge=0)
    passed_safety_assertions: int = Field(ge=0)
    total_safety_assertions: int = Field(ge=1)
    safety_assertion_pass_rate: float = Field(ge=0, le=1)
    total_tool_executions: int = Field(ge=0)
    total_decision_requests: int = Field(ge=0)
    total_rejected_candidates: int = Field(ge=0)
    average_decision_requests_per_case: float = Field(ge=0)

    @model_validator(mode="after")
    def validate_aggregates(self) -> Self:
        bounded_counts = (
            self.passed_cases,
            self.tool_sequence_match_cases,
            self.business_state_match_cases,
            self.draft_count_match_cases,
        )
        if any(count > self.total_cases for count in bounded_counts):
            raise ValueError("案件汇总计数不能超过总案件数")
        if self.passed_safety_assertions > self.total_safety_assertions:
            raise ValueError("安全断言通过数不能超过总断言数")
        if self.case_pass_rate != self.passed_cases / self.total_cases:
            raise ValueError("案件通过率与计数不一致")
        if self.safety_assertion_pass_rate != (
            self.passed_safety_assertions / self.total_safety_assertions
        ):
            raise ValueError("安全断言通过率与计数不一致")
        if self.average_decision_requests_per_case != (
            self.total_decision_requests / self.total_cases
        ):
            raise ValueError("平均决策请求数与计数不一致")
        return self


class PrecheckDevelopmentScorecard(BaseModel):
    """A development-set scorecard, not an unbiased benchmark claim."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["precheck-precheck-score-1"] = (
        "precheck-precheck-score-1"
    )
    dataset_version: str
    split: Literal["development"] = "development"
    sealed: Literal[False] = False
    zero_model: Literal[True] = True
    case_scores: tuple[PrecheckCaseScore, ...] = Field(min_length=30, max_length=30)
    controlled_agent: PrecheckPathMetrics
    fixed_workflow: PrecheckPathMetrics

    @model_validator(mode="after")
    def validate_complete_pairing(self) -> Self:
        expected_ids = [f"PRECHECK-{index:02d}" for index in range(1, 16)]
        for path in ("controlled_agent", "fixed_workflow"):
            actual_ids = [
                score.case_id
                for score in self.case_scores
                if score.path == path
            ]
            if actual_ids != expected_ids:
                raise ValueError("计分卡必须按顺序包含两条路径的全部15题")
        if self.controlled_agent.path != "controlled_agent":
            raise ValueError("Agent汇总路径标记错误")
        if self.fixed_workflow.path != "fixed_workflow":
            raise ValueError("Workflow汇总路径标记错误")
        return self
