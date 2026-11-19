"""V2.4统一Trace的数据契约。

Trace刻意不提供任意 ``metadata`` 字典。这样调用方只能记录经过白名单
约束的控制字段，不能顺手把Prompt、任务正文、工具参数或密钥写入轨迹。
"""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


TraceEventType = Literal[
    "model_decision",
    "action_guard",
    "tool_execution",
    "observation_recorded",
    "loop_stopped",
    "task_resumed",
]

TraceOutcome = Literal[
    "proposed",
    "allowed",
    "invalid_arguments",
    "permission_denied",
    "not_executed",
    "succeeded",
    "timeout",
    "rate_limited",
    "service_unavailable",
    "connection_error",
    "response_contract_error",
    "recorded",
    "completed",
    "tool_failed",
    "step_limit",
    "decision_limit",
    "awaiting_user_input",
    "resumed",
]


class AgentTraceEvent(BaseModel):
    """一次受控节点事件。

    不记录绝对时间戳，避免把机器时间当成业务事实；测试可以注入单调时钟，
    因而事件顺序和耗时能够确定性复现。
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    sequence: int = Field(ge=1)
    event_type: TraceEventType
    outcome: TraceOutcome
    duration_ms: float = Field(ge=0)
    tool_name: Literal[
        "list_documents",
        "list_document_metadata",
        "rag_ask",
        "unapproved_tool",
    ] | None = None
    attempts: int = Field(default=0, ge=0)
    decision_rounds: int = Field(ge=0)
    tool_attempts: int = Field(ge=0)
    remaining_time_seconds: float = Field(ge=0)

    @model_validator(mode="after")
    def validate_tool_fields(self) -> Self:
        tool_events = {
            "model_decision",
            "action_guard",
            "tool_execution",
            "observation_recorded",
        }
        if self.event_type in tool_events and self.tool_name is None:
            raise ValueError("工具相关Trace事件必须包含安全工具名")
        if self.event_type == "loop_stopped" and self.tool_name is not None:
            raise ValueError("停止事件不能包含工具名")
        if self.event_type != "tool_execution" and self.attempts != 0:
            raise ValueError("只有工具执行事件可以记录尝试次数")
        return self
