"""HTTP contracts for interactive source-backed V2 Agent sessions."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.source_backed_agent_loop import (
    SourceBackedAgentTraceEvent,
    SourceBackedLoopStopReason,
)
from app.models.source_backed_agent_state import SourceBackedAgentState
from app.models.source_backed_agent_state import MaterialGapStrategy
from app.models.source_backed_material_review import MaterialReviewMode
from app.models.source_backed_precheck_input import (
    SourceBackedPrecheckApplication,
)


SOURCE_BACKED_AGENT_API_SCHEMA_VERSION = "source-backed-agent-session-1"
SourceBackedCatalogMode = Literal[
    "development_demo",
    "governed_source",
]
SourceBackedDecisionMode = Literal[
    "deterministic_local",
    "model",
]
SourceBackedPolicyBackend = Literal[
    "local_catalog_evidence",
    "http_rag",
]


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceBackedAgentSessionStartRequest(_FrozenModel):
    application: SourceBackedPrecheckApplication
    catalog_mode: SourceBackedCatalogMode = "development_demo"
    decision_mode: SourceBackedDecisionMode = "deterministic_local"
    material_review_mode: MaterialReviewMode = "deterministic_structured"
    material_gap_strategy: MaterialGapStrategy = "request_supplement"


class SourceBackedAgentSessionSnapshot(_FrozenModel):
    schema_version: Literal["source-backed-agent-session-1"] = (
        SOURCE_BACKED_AGENT_API_SCHEMA_VERSION
    )
    session_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    catalog_mode: SourceBackedCatalogMode
    decision_mode: SourceBackedDecisionMode
    decision_model: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
    )
    material_review_mode: MaterialReviewMode
    material_review_model: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
    )
    policy_backend: SourceBackedPolicyBackend
    catalog_version: str
    corpus_version: str
    safety_notice: str = Field(min_length=1)
    state: SourceBackedAgentState
    latest_loop_stop_reason: SourceBackedLoopStopReason
    runs_completed: int = Field(ge=1)
    user_responses_applied: int = Field(ge=0)
    rag_retrieval_calls: int = Field(ge=0)
    decision_model_calls: int = Field(ge=0)
    material_review_model_calls: int = Field(ge=0)
    trace_events: tuple[SourceBackedAgentTraceEvent, ...] = ()
    formal_submission_performed: Literal[False] = False
    payment_performed: Literal[False] = False

    @model_validator(mode="after")
    def validate_snapshot(self) -> Self:
        if tuple(event.sequence for event in self.trace_events) != tuple(
            range(1, len(self.trace_events) + 1)
        ):
            raise ValueError("会话累计Trace序号必须从1开始连续递增")
        expected_stop = {
            "awaiting_user_input": "awaiting_user_input",
            "human_review": "human_review_required",
            "completed": "completed",
            "stopped": "stopped",
        }.get(self.state.status)
        if expected_stop is not None and self.latest_loop_stop_reason != expected_stop:
            raise ValueError("会话停止原因与Agent状态不一致")
        if self.catalog_mode == "development_demo" and (
            "开发演示" not in self.safety_notice
        ):
            raise ValueError("开发演示模式必须明确标注其非正式性质")
        if self.material_review_mode == "model" and (
            self.material_review_model is None
        ):
            raise ValueError("模型材料审查模式必须公开实际模型名称")
        if self.material_review_mode != "model" and (
            self.material_review_model is not None
        ):
            raise ValueError("结构化材料审查模式不能伪装为模型调用")
        if self.decision_mode == "model" and self.decision_model is None:
            raise ValueError("模型编排模式必须公开实际模型名称")
        if self.decision_mode != "model" and self.decision_model is not None:
            raise ValueError("确定性编排模式不能伪装为模型调用")
        if self.decision_mode != "model" and self.decision_model_calls:
            raise ValueError("确定性编排模式不能记录模型决策调用")
        if self.material_review_mode != "model" and self.material_review_model_calls:
            raise ValueError("结构化材料审查不能记录模型调用")
        if self.policy_backend != "http_rag" and self.rag_retrieval_calls:
            raise ValueError("本地制度后端不能记录HTTP RAG调用")
        return self
