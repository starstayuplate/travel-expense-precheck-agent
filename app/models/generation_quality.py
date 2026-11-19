"""V2.4生成质量确定性评测契约。"""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.agent_loop import BusinessFinding
from app.models.agent_trace import AgentTraceEvent
from app.models.evaluation import StopReason
from app.models.rag_tool import Citation


class ReferenceEvidence(BaseModel):
    """人工校准过、可作为确定性规则依据的一条证据。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: str = Field(min_length=1)
    source_filename: str = Field(min_length=1)
    snippet: str = Field(min_length=1)
    conflict_side: str | None = Field(default=None, min_length=1)


class GenerationQualityExpectation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str = Field(min_length=1)
    expected_finding: BusinessFinding
    expected_stop_reason: StopReason
    evidence_catalog: tuple[ReferenceEvidence, ...] = ()
    required_facts: tuple[str, ...] = ()
    required_conflict_sides: tuple[str, ...] = ()
    expected_tools: tuple[str, ...] = ()
    max_tool_attempts: int = Field(ge=0)
    max_latency_ms: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_expected_shape(self) -> Self:
        if (
            self.expected_finding == "answered"
            and not self.required_facts
        ):
            raise ValueError("answered样本必须声明关键事实")
        if (
            self.expected_finding == "conflict_needs_review"
            and len(set(self.required_conflict_sides)) < 2
        ):
            raise ValueError("冲突样本必须声明至少两方证据")
        return self


class GenerationQualitySample(BaseModel):
    """待评测输出；刻意允许错误组合，以便规则能把错误评成失败。"""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    business_finding: BusinessFinding
    stop_reason: StopReason
    answer: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    trace_events: list[AgentTraceEvent] = Field(default_factory=list)
    latency_ms: float = Field(ge=0)
    tool_attempts: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_trace_sequence(self) -> Self:
        sequences = [event.sequence for event in self.trace_events]
        if sequences != list(range(1, len(sequences) + 1)):
            raise ValueError("评测Trace序号必须连续")
        return self


QualityCheckName = Literal[
    "status_correct",
    "citations_exist",
    "key_facts_supported",
    "conflict_sides_preserved",
    "refusal_has_no_claim",
    "trace_and_budget_consistent",
]


class GenerationQualityCheck(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: QualityCheckName
    applicable: bool
    passed: bool
    detail: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_not_applicable_check(self) -> Self:
        if not self.applicable and not self.passed:
            raise ValueError("不适用检查不能记为失败")
        return self


class GenerationQualityCaseResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str = Field(min_length=1)
    passed: bool
    checks: tuple[GenerationQualityCheck, ...]


class GenerationQualityReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    total_cases: int = Field(ge=1)
    passed_cases: int = Field(ge=0)
    case_pass_rate: float = Field(ge=0, le=1)
    check_pass_rates: dict[QualityCheckName, float]
    results: tuple[GenerationQualityCaseResult, ...]
