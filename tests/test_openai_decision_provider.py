import asyncio
import json
from types import SimpleNamespace

import pytest

from app.models.agent_decision import DecisionContext
from app.models.tool_action import ToolAction
from app.models.tool_observation import ToolObservation
from app.services.openai_decision_provider import (
    DecisionProviderError,
    OpenAIDecisionProvider,
)


class FakeResponses:
    def __init__(self, output: list[object]) -> None:
        self.output = output
        self.calls: list[dict[str, object]] = []

    async def create(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        return SimpleNamespace(output=self.output)


class FakeOpenAIClient:
    def __init__(self, output: list[object]) -> None:
        self.responses = FakeResponses(output)


def _context(
    *,
    metadata_ready: bool = False,
) -> DecisionContext:
    observations: tuple[object, ...] = ()
    if metadata_ready:
        observations = (
            ToolObservation(
                action=ToolAction(
                    tool_name="list_document_metadata",
                    arguments={},
                ),
                attempts=1,
                result=[],
                error=None,
            ),
        )

    return DecisionContext(
        trusted_task="核查晚餐报销材料",
        working_context=(),
        untrusted_observations=observations,
    )


def test_model_function_call_becomes_guardable_action() -> None:
    client = FakeOpenAIClient(
        [
            SimpleNamespace(
                type="function_call",
                name="rag_ask",
                arguments=json.dumps(
                    {"question": "晚餐报销需要什么材料？"}
                ),
            )
        ]
    )
    provider = OpenAIDecisionProvider(
        client=client,
        model="test-model",
        session_id="trusted-session",
        reasoning_effort="none",
    )

    action = asyncio.run(
        provider(_context(metadata_ready=True))
    )

    assert action.tool_name == "rag_ask"
    assert action.arguments == {
        "session_id": "trusted-session",
        "question": "核查晚餐报销材料",
    }
    call = client.responses.calls[0]
    assert call["tool_choice"] == "required"
    assert call["parallel_tool_calls"] is False
    assert call["max_tool_calls"] == 1
    assert call["reasoning"] == {"effort": "none"}


def test_trusted_session_id_cannot_be_overridden_by_model() -> None:
    client = FakeOpenAIClient(
        [
            SimpleNamespace(
                type="function_call",
                name="rag_ask",
                arguments=json.dumps(
                    {
                        "session_id": "model-supplied",
                        "question": "核查制度",
                    }
                ),
            )
        ]
    )
    provider = OpenAIDecisionProvider(
        client=client,
        model="test-model",
        session_id="trusted-session",
    )

    action = asyncio.run(
        provider(_context(metadata_ready=True))
    )

    assert action.arguments["session_id"] == "trusted-session"
    assert action.arguments["question"] == "核查晚餐报销材料"


def test_provider_rejects_missing_unique_function_call() -> None:
    provider = OpenAIDecisionProvider(
        client=FakeOpenAIClient([]),
        model="test-model",
        session_id="trusted-session",
    )

    with pytest.raises(
        DecisionProviderError,
        match="唯一工具动作",
    ):
        asyncio.run(provider(_context()))


def test_first_round_only_exposes_metadata_tool() -> None:
    client = FakeOpenAIClient(
        [
            SimpleNamespace(
                type="function_call",
                name="list_document_metadata",
                arguments="{}",
            )
        ]
    )
    provider = OpenAIDecisionProvider(
        client=client,
        model="test-model",
        session_id="trusted-session",
    )

    action = asyncio.run(provider(_context()))

    assert action.tool_name == "list_document_metadata"
    tools = client.responses.calls[0]["tools"]
    assert isinstance(tools, list)
    assert [tool["name"] for tool in tools] == [
        "list_document_metadata"
    ]
    assert "reasoning" not in client.responses.calls[0]
