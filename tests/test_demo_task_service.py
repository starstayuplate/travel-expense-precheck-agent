import asyncio

import pytest

from app.models.task_api import AgentTaskRequest
from app.services.task_service import (
    DemoAgentTaskService,
    LiveModeUnavailable,
)


def test_demo_service_returns_controlled_answer_with_evidence() -> None:
    result = asyncio.run(
        DemoAgentTaskService().run_task(
            AgentTaskRequest(
                session_id="demo_001",
                question="晚餐报销需要什么材料？",
                mode="demo",
            )
        )
    )

    assert result.mode == "demo"
    assert result.business_finding == "answered"
    assert result.stop_reason == "completed"
    assert result.answer == "申请时需提供加班审批记录和合规发票。"
    assert result.tool_attempts == 2
    assert result.decision_rounds == 2
    assert len(result.citations) == 1
    assert result.citations[0].source_filename == "DOC-011_加班餐费补贴规定.md"
    assert any("Mock" in warning for warning in result.warnings)


def test_demo_service_refuses_question_without_preset_evidence() -> None:
    result = asyncio.run(
        DemoAgentTaskService().run_task(
            AgentTaskRequest(
                session_id="demo_002",
                question="公司是否允许携带宠物？",
                mode="demo",
            )
        )
    )

    assert result.business_finding == "insufficient_evidence"
    assert result.stop_reason == "completed"
    assert result.answer is None
    assert result.citations == []
    assert result.tool_attempts == 2
    assert result.decision_rounds == 2
    assert any("预设证据" in warning for warning in result.warnings)


def test_demo_service_never_silently_handles_live_mode() -> None:
    with pytest.raises(LiveModeUnavailable, match="真实RAG地址尚未配置"):
        asyncio.run(
            DemoAgentTaskService().run_task(
                AgentTaskRequest(
                    session_id="live_001",
                    question="晚餐报销需要什么材料？",
                    mode="live",
                )
            )
        )
