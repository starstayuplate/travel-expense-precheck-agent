"""Frozen machine-readable evidence for the Precheck development comparison."""

from datetime import datetime
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.precheck_evaluation_run import PrecheckPairedExecution
from app.models.precheck_evaluation_score import PrecheckDevelopmentScorecard


PrecheckReportLimitation = Literal[
    "development_set_not_sealed",
    "zero_model_decider",
    "no_latency_benchmark",
    "no_generalization_claim",
]


class PrecheckReportProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset_path: str = Field(min_length=1, max_length=300)
    dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    dataset_version: str
    split: Literal["development"] = "development"
    sealed: Literal[False] = False
    execution_mode: Literal["zero_model"] = "zero_model"
    model_calls: Literal[0] = 0
    network_calls: Literal[0] = 0
    real_rag_calls: Literal[0] = 0
    limitations: tuple[PrecheckReportLimitation, ...] = (
        "development_set_not_sealed",
        "zero_model_decider",
        "no_latency_benchmark",
        "no_generalization_claim",
    )

    @model_validator(mode="after")
    def validate_limitations(self) -> Self:
        if len(set(self.limitations)) != len(self.limitations):
            raise ValueError("报告限制项不能重复")
        required = {
            "development_set_not_sealed",
            "zero_model_decider",
            "no_generalization_claim",
        }
        if not required.issubset(self.limitations):
            raise ValueError("开发集报告必须保留范围限制")
        return self


class PrecheckComparisonReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["precheck-comparison-report-1"] = (
        "precheck-comparison-report-1"
    )
    report_id: str = Field(
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z0-9_.-]+$",
    )
    generated_at: datetime
    provenance: PrecheckReportProvenance
    executions: tuple[PrecheckPairedExecution, ...] = Field(
        min_length=15,
        max_length=15,
    )
    scorecard: PrecheckDevelopmentScorecard

    @model_validator(mode="after")
    def validate_report_consistency(self) -> Self:
        if self.generated_at.tzinfo is None:
            raise ValueError("报告生成时间必须包含时区")
        if self.scorecard.dataset_version != self.provenance.dataset_version:
            raise ValueError("报告来源与计分卡的数据集版本不一致")
        expected_ids = tuple(f"PRECHECK-{index:02d}" for index in range(1, 16))
        if tuple(item.case_id for item in self.executions) != expected_ids:
            raise ValueError("报告必须按顺序包含PRECHECK-01至PRECHECK-15执行记录")
        score_ids = {
            score.case_id for score in self.scorecard.case_scores
        }
        if score_ids != set(expected_ids):
            raise ValueError("计分卡与执行记录的案件范围不一致")
        return self
