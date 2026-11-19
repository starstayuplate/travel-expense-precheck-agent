"""把 OpenAI Responses 函数调用适配为受控 ToolAction。"""

import json
from typing import Any

from app.models.agent_decision import DecisionContext
from app.models.tool_action import ToolAction
from app.services.context_budget import serialize_decision_input


class DecisionProviderError(RuntimeError):
    """模型服务不可用，或没有返回唯一合法工具调用。"""


READ_ONLY_FUNCTION_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "list_document_metadata",
        "description": (
            "读取制度文档的可信元数据。首次调查或需要确认"
            "制度是否启用、何时生效时优先调用。"
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "list_documents",
        "description": "读取当前知识库中的文档清单。",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "rag_ask",
        "description": (
            "使用企业制度证据回答调查问题。"
            "应用程序会注入可信会话ID和原始任务，"
            "模型只负责选择是否调用该工具。"
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
        "strict": True,
    },
]


class OpenAIDecisionProvider:
    """每轮让模型提出一个候选只读动作，不执行工具。"""

    def __init__(
        self,
        *,
        client: Any,
        model: str,
        session_id: str,
        reasoning_effort: str | None = None,
    ) -> None:
        self._client = client
        self._model = model
        self._session_id = session_id
        self._reasoning_effort = reasoning_effort

    async def __call__(
        self,
        context: DecisionContext,
    ) -> ToolAction:
        tools = _available_function_tools(context)

        try:
            request: dict[str, Any] = {
                "model": self._model,
                "instructions": "\n".join(
                    context.system_constraints
                ),
                "input": serialize_decision_input(context),
                "tools": tools,
                "tool_choice": "required",
                "parallel_tool_calls": False,
                "max_tool_calls": 1,
                "max_output_tokens": (
                    context.budget_report.reserved_output_tokens
                    if context.budget_report is not None
                    else 512
                ),
                "store": False,
            }
            if self._reasoning_effort is not None:
                request["reasoning"] = {
                    "effort": self._reasoning_effort,
                }

            response = await self._client.responses.create(
                **request,
            )
        except TimeoutError as error:
            raise DecisionProviderError(
                "模型决策服务暂时不可用"
            ) from error
        except Exception as error:
            # 延迟导入，使Demo模式不加载真实模型SDK。
            from openai import OpenAIError

            if isinstance(error, OpenAIError):
                raise DecisionProviderError(
                    "模型决策服务暂时不可用"
                ) from error
            raise

        function_calls = [
            item
            for item in response.output
            if item.type == "function_call"
        ]
        if len(function_calls) != 1:
            raise DecisionProviderError(
                "模型没有返回唯一工具动作"
            )

        call = function_calls[0]
        allowed_names = {
            str(tool["name"])
            for tool in tools
        }
        if call.name not in allowed_names:
            raise DecisionProviderError(
                "模型选择了本轮未开放的工具"
            )

        try:
            arguments = json.loads(call.arguments)
        except (json.JSONDecodeError, TypeError) as error:
            raise DecisionProviderError(
                "模型工具参数不是合法JSON"
            ) from error

        if not isinstance(arguments, dict):
            raise DecisionProviderError(
                "模型工具参数必须是对象"
            )

        if call.name == "rag_ask":
            arguments = {
                "session_id": self._session_id,
                "question": context.trusted_task,
            }

        return ToolAction(
            tool_name=call.name,
            arguments=arguments,
        )


def _has_metadata_observation(
    context: DecisionContext,
) -> bool:
    if context.metadata_ready:
        return True
    for observation in context.untrusted_observations:
        action = getattr(observation, "action", None)
        if (
            getattr(action, "tool_name", None)
            == "list_document_metadata"
            and getattr(observation, "result", None)
            is not None
        ):
            return True
    return False


def _successful_tool_names(
    context: DecisionContext,
) -> set[str]:
    # successful_tool_names是由完整循环状态生成的可信控制字段，
    # 不会因为较大的观察正文被上下文预算裁掉而丢失。
    successful: set[str] = set(context.successful_tool_names)
    for observation in context.untrusted_observations:
        action = getattr(observation, "action", None)
        name = getattr(action, "tool_name", None)
        if (
            isinstance(name, str)
            and getattr(observation, "result", None) is not None
            and getattr(observation, "error", None) is None
        ):
            successful.add(name)
    return successful


def _available_function_tools(
    context: DecisionContext,
) -> list[dict[str, Any]]:
    """成功的清单动作不再开放，避免无新增价值的重复调用。"""

    if not _has_metadata_observation(context):
        return [READ_ONLY_FUNCTION_TOOLS[0]]
    successful = _successful_tool_names(context)
    successful.add("list_document_metadata")
    return [
        tool
        for tool in READ_ONLY_FUNCTION_TOOLS
        if (
            tool["name"] == "rag_ask"
            or tool["name"] not in successful
        )
    ]
