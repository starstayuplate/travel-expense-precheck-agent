"""正式工具 Observation 契约测试。"""

import pytest
from pydantic import ValidationError

from app.models.rag_tool import RagToolResult
from app.models.tool_action import ToolAction
from app.models.tool_observation import ToolObservation


def _action() -> ToolAction:
    return ToolAction(
        tool_name="rag_ask",
        arguments={
            "session_id": "session-38",
            "question": "晚餐报销需要什么材料？",
        },
    )


def _result() -> RagToolResult:
    return RagToolResult(
        status="refused",
        answer=None,
        citations=[],
        detail="资料中没有足够信息。",
    )


def test_accepts_successful_observation_after_one_attempt() -> None:
    observation = ToolObservation(
        action=_action(),
        attempts=1,
        result=_result(),
        error=None,
    )

    assert observation.attempts == 1
    assert observation.result is not None
    assert observation.error is None


def test_accepts_invalid_arguments_before_tool_attempt() -> None:
    observation = ToolObservation(
        action=_action(),
        attempts=0,
        result=None,
        error="invalid_arguments",
    )

    assert observation.attempts == 0


def test_accepts_timeout_after_tool_attempt() -> None:
    observation = ToolObservation(
        action=_action(),
        attempts=1,
        result=None,
        error="timeout",
    )

    assert observation.error == "timeout"


def test_rejects_observation_with_both_result_and_error() -> None:
    with pytest.raises(ValidationError):
        ToolObservation(
            action=_action(),
            attempts=1,
            result=_result(),
            error="timeout",
        )


def test_rejects_observation_without_result_or_error() -> None:
    with pytest.raises(ValidationError):
        ToolObservation(
            action=_action(),
            attempts=1,
            result=None,
            error=None,
        )


def test_rejects_success_with_zero_attempts() -> None:
    with pytest.raises(ValidationError):
        ToolObservation(
            action=_action(),
            attempts=0,
            result=_result(),
            error=None,
        )


def test_rejects_pre_execution_error_after_attempt() -> None:
    with pytest.raises(ValidationError):
        ToolObservation(
            action=_action(),
            attempts=1,
            result=None,
            error="invalid_arguments",
        )


def test_rejects_execution_error_without_attempt() -> None:
    with pytest.raises(ValidationError):
        ToolObservation(
            action=_action(),
            attempts=0,
            result=None,
            error="timeout",
        )
