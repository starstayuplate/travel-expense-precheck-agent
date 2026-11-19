"""Decision providers that select only from host-enumerated V2 candidates."""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from app.models.source_backed_agent_action import (
    SourceBackedCandidateSelection,
)
from app.models.source_backed_agent_loop import SourceBackedAgentDecisionContext
from app.services.openai_decision_provider import DecisionProviderError


_SYSTEM_INSTRUCTIONS = """你是差旅材料预审Agent的决策器。
程序已经枚举当前状态下全部合法下一步。你必须且只能选择其中一个候选，不能创造工具、参数、规则或业务事实。
优先推进可安全自动处理的工作项；在信息不足时选择用户输入；制度有效性或异常需要人工判断时选择人工审核；只有本次实际申报的全部工作项均已就绪时才能选择创建草稿。
candidate_id必须来自当前候选快照，reason_code必须属于该候选的allowed_reason_codes。
你只负责选择，程序将重新校验并执行实际动作。"""


class DeterministicSourceBackedDecisionProvider:
    """A clearly labelled no-model policy for local debugging and tests."""

    mode = "deterministic_local"

    def __call__(
        self,
        context: SourceBackedAgentDecisionContext,
    ) -> SourceBackedCandidateSelection:
        candidate = context.candidate_snapshot.candidates[0]
        return SourceBackedCandidateSelection(
            candidate_id=candidate.candidate_id,
            observed_state_version=context.state_version,
            reason_code=candidate.allowed_reason_codes[0],
        )


class OpenAISourceBackedDecisionProvider:
    """Ask a model for one candidate selection without exposing tool effects."""

    mode = "model"

    def __init__(
        self,
        *,
        client: Any,
        model: str,
        reasoning_effort: str | None = None,
    ) -> None:
        self._client = client
        self._model = model
        self._reasoning_effort = reasoning_effort

    @property
    def model_name(self) -> str:
        """Return the configured model for session-level audit output."""

        return self._model

    async def __call__(
        self,
        context: SourceBackedAgentDecisionContext,
    ) -> SourceBackedCandidateSelection:
        candidates = context.candidate_snapshot.candidates
        allowed_ids = [item.candidate_id for item in candidates]
        allowed_reasons = sorted(
            {
                reason
                for candidate in candidates
                for reason in candidate.allowed_reason_codes
            }
        )
        tool = {
            "type": "function",
            "name": "select_source_backed_candidate",
            "description": "从程序提供的当前合法候选中选择唯一下一步。",
            "parameters": {
                "type": "object",
                "properties": {
                    "candidate_id": {
                        "type": "string",
                        "enum": allowed_ids,
                    },
                    "reason_code": {
                        "type": "string",
                        "enum": allowed_reasons,
                    },
                },
                "required": ["candidate_id", "reason_code"],
                "additionalProperties": False,
            },
            "strict": True,
        }
        request: dict[str, Any] = {
            "model": self._model,
            "instructions": _SYSTEM_INSTRUCTIONS,
            "input": context.model_dump_json(),
            "tools": [tool],
            "tool_choice": "required",
            "parallel_tool_calls": False,
            "max_tool_calls": 1,
            "max_output_tokens": 256,
            "store": False,
        }
        if self._reasoning_effort is not None:
            request["reasoning"] = {"effort": self._reasoning_effort}

        try:
            response = await self._client.responses.create(**request)
        except Exception as error:
            raise DecisionProviderError("V2模型决策服务暂时不可用") from error

        function_calls = [
            item
            for item in getattr(response, "output", ())
            if getattr(item, "type", None) == "function_call"
        ]
        if len(function_calls) != 1:
            raise DecisionProviderError("V2模型没有返回唯一候选选择")
        call = function_calls[0]
        if getattr(call, "name", None) != "select_source_backed_candidate":
            raise DecisionProviderError("V2模型调用了未开放的决策函数")

        try:
            arguments = json.loads(call.arguments)
        except (json.JSONDecodeError, TypeError, AttributeError) as error:
            raise DecisionProviderError("V2模型决策参数不是合法JSON") from error
        if not isinstance(arguments, dict):
            raise DecisionProviderError("V2模型决策参数必须是对象")

        candidate_id = arguments.get("candidate_id")
        candidate = next(
            (
                item
                for item in candidates
                if item.candidate_id == candidate_id
            ),
            None,
        )
        if candidate is None:
            raise DecisionProviderError("V2模型选择了当前快照之外的候选")
        reason_code = arguments.get("reason_code")
        if reason_code not in candidate.allowed_reason_codes:
            raise DecisionProviderError("V2模型理由不属于所选候选")

        try:
            return SourceBackedCandidateSelection(
                candidate_id=candidate.candidate_id,
                observed_state_version=context.state_version,
                reason_code=reason_code,
            )
        except ValidationError as error:
            raise DecisionProviderError("V2模型选择不符合决策契约") from error
