import asyncio
import json
from types import SimpleNamespace

import pytest

from app.models.agent_decision import DecisionContext
from app.services.chat_decision_provider import (
    ChatCompletionsDecisionProvider,
)
from app.services.openai_decision_provider import DecisionProviderError


class FakeCompletions:
    def __init__(self, responses: list[object]) -> None:
        self.responses = responses
        self.calls: list[dict[str, object]] = []

    async def create(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        return self.responses.pop(0)


def response(tool_name: str, arguments: object) -> object:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    tool_calls=[
                        SimpleNamespace(
                            function=SimpleNamespace(
                                name=tool_name,
                                arguments=json.dumps(
                                    arguments,
                                    ensure_ascii=False,
                                ),
                            )
                        )
                    ]
                )
            )
        ]
    )


def context(*, metadata_ready: bool) -> DecisionContext:
    return DecisionContext(
        trusted_task="核查武汉住宿费标准",
        working_context=(),
        untrusted_observations=(),
        metadata_ready=metadata_ready,
    )


def test_before_metadata_only_exposes_metadata_tool() -> None:
    completions = FakeCompletions(
        [response("list_document_metadata", {})]
    )
    provider = ChatCompletionsDecisionProvider(
        client=SimpleNamespace(
            chat=SimpleNamespace(completions=completions)
        ),
        model="test-model",
        session_id="session-1",
    )

    action = asyncio.run(provider(context(metadata_ready=False)))

    assert action.tool_name == "list_document_metadata"
    assert [
        item["function"]["name"]
        for item in completions.calls[0]["tools"]
    ] == ["list_document_metadata"]
    assert "strict" not in completions.calls[0]["tools"][0]["function"]


def test_rag_arguments_are_replaced_with_trusted_values() -> None:
    completions = FakeCompletions(
        [
            response(
                "rag_ask",
                {
                    "session_id": "model-session",
                    "question": "模型改写的问题",
                    "allowed_document_ids": ["doc-blocked"],
                },
            )
        ]
    )
    provider = ChatCompletionsDecisionProvider(
        client=SimpleNamespace(
            chat=SimpleNamespace(completions=completions)
        ),
        model="deepseek-flash",
        session_id="trusted-session",
        thinking_disabled=True,
    )

    action = asyncio.run(provider(context(metadata_ready=True)))

    assert action.arguments == {
        "session_id": "trusted-session",
        "question": "核查武汉住宿费标准",
    }
    assert completions.calls[0]["extra_body"] == {
        "thinking": {"type": "disabled"}
    }


def test_rejects_multiple_or_missing_tool_calls() -> None:
    provider = ChatCompletionsDecisionProvider(
        client=SimpleNamespace(
            chat=SimpleNamespace(
                completions=FakeCompletions(
                    [SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[]))])]
                )
            )
        ),
        model="test-model",
        session_id="session-1",
    )

    with pytest.raises(DecisionProviderError, match="唯一工具动作"):
        asyncio.run(provider(context(metadata_ready=True)))
