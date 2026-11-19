"""Agent Web API 的请求契约。"""

from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from app.models.rag_tool import Citation
from app.models.agent_trace import AgentTraceEvent


class AgentTaskRequest(BaseModel):
    """一次受控调查任务的请求。

    当前只是红灯阶段的最小模型。请先运行测试，再由学习者补充
    空白去除、长度、格式和额外字段拒绝等约束。
    """
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    mode: Literal["demo", "live"] = "demo"

    session_id: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    question: str = Field(
        min_length=1,
        max_length=2000,
    )


class AgentTaskResponse(BaseModel):
    """一次受控调查任务对外返回的稳定结构。"""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    mode: Literal["demo", "live"]
    business_finding: Literal[
        "answered",
        "insufficient_evidence",
        "conflict_needs_review",
        "unresolved",
        "unknown",
    ]
    stop_reason: Literal[
        "completed",
        "tool_failed",
        "step_limit",
        "decision_limit",
        "timeout",
        "permission_denied",
        "awaiting_user_input",
    ]
    answer: str | None = None
    clarification_question: str | None = Field(
        default=None,
        min_length=1,
        max_length=500,
    )
    citations: list[Citation] = Field(default_factory=list)
    tool_attempts: int = Field(ge=0)
    decision_rounds: int = Field(ge=0)
    warnings: list[str] = Field(default_factory=list)
    trace_events: list[AgentTraceEvent] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_clarification_state(self) -> Self:
        is_waiting = self.stop_reason == "awaiting_user_input"
        has_question = self.clarification_question is not None

        if is_waiting != has_question:
            raise ValueError(
                "等待用户状态必须且只能包含一个追问"
            )

        return self
