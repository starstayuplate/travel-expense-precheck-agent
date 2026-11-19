"""把Chat Completions工具调用适配为受控ToolAction。"""

from __future__ import annotations

import json
from typing import Any

from app.models.agent_decision import DecisionContext
from app.models.tool_action import ToolAction
from app.services.context_budget import serialize_decision_input
from app.services.openai_decision_provider import (
    _available_function_tools,
    DecisionProviderError,
)


def _chat_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["parameters"],
            },
        }
        for tool in tools
    ]


class ChatCompletionsDecisionProvider:
    """每轮取得一个模型候选动作，参数边界仍由程序控制。"""

    def __init__(
        self,
        *,
        client: Any,
        model: str,
        session_id: str,
        temperature: float = 0.0,
        thinking_disabled: bool = False,
    ) -> None:
        self._client = client
        self._model = model
        self._session_id = session_id
        self._temperature = temperature
        self._thinking_disabled = thinking_disabled

    async def __call__(self, context: DecisionContext) -> ToolAction:
        available = _available_function_tools(context)
        request: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {
                    "role": "system",
                    "content": "\n".join(context.system_constraints),
                },
                {
                    "role": "user",
                    "content": serialize_decision_input(context),
                },
            ],
            "tools": _chat_tools(available),
            "tool_choice": "required",
            "parallel_tool_calls": False,
            "temperature": self._temperature,
            "max_tokens": (
                context.budget_report.reserved_output_tokens
                if context.budget_report is not None
                else 512
            ),
        }
        if self._thinking_disabled:
            request["extra_body"] = {"thinking": {"type": "disabled"}}

        try:
            response = await self._client.chat.completions.create(**request)
        except Exception as error:
            raise DecisionProviderError(
                "模型决策服务暂时不可用"
            ) from error

        choices = getattr(response, "choices", None)
        if not choices:
            raise DecisionProviderError("模型没有返回决策结果")
        tool_calls = getattr(choices[0].message, "tool_calls", None) or []
        if len(tool_calls) != 1:
            raise DecisionProviderError("模型没有返回唯一工具动作")

        function = tool_calls[0].function
        allowed_names = {str(tool["name"]) for tool in available}
        if function.name not in allowed_names:
            raise DecisionProviderError("模型选择了本轮未开放的工具")
        try:
            arguments = json.loads(function.arguments)
        except (json.JSONDecodeError, TypeError) as error:
            raise DecisionProviderError(
                "模型工具参数不是合法JSON"
            ) from error
        if not isinstance(arguments, dict):
            raise DecisionProviderError("模型工具参数必须是对象")

        if function.name == "rag_ask":
            arguments = {
                "session_id": self._session_id,
                "question": context.trusted_task,
            }

        return ToolAction(
            tool_name=function.name,
            arguments=arguments,
        )
