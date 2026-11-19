"""等待用户后的恢复、重启与工具幂等测试。"""

import asyncio
import json
from pathlib import Path

import httpx

from app.models.agent_loop import AgentLoopState, RemainingBudget
from app.models.agent_trace import AgentTraceEvent
from app.models.task_api import AgentTaskRequest
from app.models.tool_action import ToolAction
from app.models.tool_observation import ToolObservation
from app.services.agent_recovery import resume_awaiting_state
from app.services.checkpoint_store import JsonCheckpointStore
from app.services.task_service import RoutedAgentTaskService


def _metadata_observation() -> ToolObservation:
    return ToolObservation.model_validate(
        {
            "action": {
                "tool_name": "list_document_metadata",
                "arguments": {},
            },
            "attempts": 1,
            "result": [
                {
                    "document_id": "doc-resume",
                    "source_filename": "DOC-RESUME.md",
                    "stored_filename": "resume.md",
                    "content_hash": "a" * 64,
                    "size_bytes": 100,
                    "policy_id": "DOC-046",
                    "version": "1.0",
                    "status": "active",
                    "effective_date": "2025-01-01",
                    "metadata_source": "frontmatter",
                }
            ],
            "error": None,
        }
    )


def _waiting_state_with_metadata() -> AgentLoopState:
    return AgentLoopState(
        task="那需要什么材料？",
        context=[],
        pending_action=None,
        observations=[_metadata_observation()],
        citations=[],
        business_finding="unresolved",
        stop_reason="awaiting_user_input",
        decision_rounds=1,
        tool_attempts=1,
        remaining_budget=RemainingBudget(
            decision_rounds=7,
            tool_attempts=4,
            time_seconds=100,
        ),
        awaiting_user_input=True,
        trace_events=[
            AgentTraceEvent(
                sequence=1,
                event_type="loop_stopped",
                outcome="awaiting_user_input",
                duration_ms=0,
                decision_rounds=1,
                tool_attempts=1,
                remaining_time_seconds=100,
            )
        ],
        pending_user_fields=("指代对象",),
        allowed_document_ids=("doc-resume",),
    )


def test_resume_preserves_facts_and_budget_without_tracing_body() -> None:
    waiting = _waiting_state_with_metadata()

    resumed = resume_awaiting_state(
        waiting,
        "晚餐报销需要什么材料？",
    )

    assert resumed.task == waiting.task
    assert resumed.resolved_task == "晚餐报销需要什么材料？"
    assert resumed.observations == waiting.observations
    assert resumed.allowed_document_ids == ("doc-resume",)
    assert resumed.remaining_budget == waiting.remaining_budget
    assert resumed.stop_reason is None
    assert resumed.pending_user_fields == ()
    assert resumed.trace_events[-1].event_type == "task_resumed"
    assert "晚餐报销" not in resumed.trace_events[-1].model_dump_json()


def test_resume_accumulates_business_constraints_without_replacing_task() -> None:
    waiting = AgentLoopState(
        task="四级以上专业技术岗位人员出差，住宿费标准是多少？",
        context=[],
        pending_action=None,
        observations=[],
        citations=[],
        business_finding="unresolved",
        stop_reason="awaiting_user_input",
        decision_rounds=0,
        tool_attempts=0,
        remaining_budget=RemainingBudget(
            decision_rounds=8,
            tool_attempts=5,
            time_seconds=120,
        ),
        awaiting_user_input=True,
        pending_user_fields=("城市", "经费类别"),
    )

    with_city = resume_awaiting_state(waiting, "去武汉。")

    assert with_city.task == waiting.task
    assert with_city.task_constraints == ("去武汉。",)
    assert "四级以上专业技术岗位人员" in with_city.resolved_task
    assert "去武汉" in with_city.resolved_task

    payload = with_city.model_dump()
    payload.update(
        business_finding="unresolved",
        stop_reason="awaiting_user_input",
        awaiting_user_input=True,
        pending_user_fields=("经费类别",),
    )
    waiting_for_funding = AgentLoopState.model_validate(payload)
    complete = resume_awaiting_state(
        waiting_for_funding,
        "使用其他经费。",
    )

    assert complete.task_constraints == (
        "去武汉。",
        "使用其他经费。",
    )
    assert "四级以上专业技术岗位人员" in complete.resolved_task
    assert "去武汉" in complete.resolved_task
    assert "使用其他经费" in complete.resolved_task


def test_restart_restores_waiting_demo_task(tmp_path: Path) -> None:
    store = JsonCheckpointStore(tmp_path)
    first_service = RoutedAgentTaskService(
        environment={},
        checkpoint_store=store,
    )
    waiting = asyncio.run(
        first_service.run_task(
            AgentTaskRequest(
                mode="demo",
                session_id="restart-demo",
                question="那需要什么材料？",
            )
        )
    )
    assert waiting.stop_reason == "awaiting_user_input"

    restarted_service = RoutedAgentTaskService(
        environment={},
        checkpoint_store=JsonCheckpointStore(tmp_path),
    )
    completed = asyncio.run(
        restarted_service.run_task(
            AgentTaskRequest(
                mode="demo",
                session_id="restart-demo",
                question="晚餐报销需要什么材料？",
            )
        )
    )

    assert completed.stop_reason == "completed"
    assert completed.business_finding == "answered"
    assert completed.decision_rounds == 2
    assert completed.tool_attempts == 2
    assert any(
        event.event_type == "task_resumed"
        for event in completed.trace_events
    )
    assert store.load(mode="demo", session_id="restart-demo") is None


def test_recovery_does_not_repeat_successful_metadata_tool(
    tmp_path: Path,
) -> None:
    store = JsonCheckpointStore(tmp_path)
    store.save(
        mode="live",
        session_id="resume-live",
        state=_waiting_state_with_metadata(),
    )
    paths: list[str] = []

    def rag_api(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        assert request.url.path == "/chat"
        payload = json.loads(request.content)
        assert payload["allowed_document_ids"] == ["doc-resume"]
        return httpx.Response(
            200,
            json={
                "status": "answered",
                "answer": "需要审批记录和发票。",
                "citations": [
                    {
                        "evidence_rank": 1,
                        "document_id": "doc-resume",
                        "source_filename": "DOC-RESUME.md",
                        "page_number": None,
                        "chunk_id": "chunk-resume",
                        "snippet": "需要审批记录和发票。",
                    }
                ],
                "detail": None,
            },
        )

    def decide(context: object) -> ToolAction:
        assert getattr(context, "metadata_ready") is True
        return ToolAction(
            tool_name="rag_ask",
            arguments={
                "session_id": "resume-live",
                "question": getattr(context, "trusted_task"),
            },
        )

    service = RoutedAgentTaskService(
        environment={
            "AGENT_RAG_BASE_URL": "http://rag.test",
        },
        live_transport=httpx.MockTransport(rag_api),
        live_decide=decide,
        checkpoint_store=JsonCheckpointStore(tmp_path),
    )
    response = asyncio.run(
        service.run_task(
            AgentTaskRequest(
                mode="live",
                session_id="resume-live",
                question="晚餐报销需要什么材料？",
            )
        )
    )

    assert response.business_finding == "answered"
    assert response.decision_rounds == 2
    assert response.tool_attempts == 2
    assert paths == ["/chat"]
