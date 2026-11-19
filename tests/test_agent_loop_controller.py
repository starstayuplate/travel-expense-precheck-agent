"""统一受控 Agent 循环集成测试。"""

import asyncio

from app.models.agent_loop import AgentLoopState, RemainingBudget
from app.models.rag_tool import Citation, RagToolResult
from app.models.tool_action import ToolAction
from app.models.tool_execution import DocumentListExecution, RagAskExecution
from app.services.agent_loop_controller import run_controlled_loop


def _initial_state(
    *,
    decision_budget: int = 2,
    tool_budget: int = 2,
    time_budget: float = 60.0,
) -> AgentLoopState:
    return AgentLoopState(
        task="核查晚餐报销材料",
        context=[],
        pending_action=None,
        observations=[],
        citations=[],
        business_finding=None,
        stop_reason=None,
        decision_rounds=0,
        tool_attempts=0,
        remaining_budget=RemainingBudget(
            decision_rounds=decision_budget,
            tool_attempts=tool_budget,
            time_seconds=time_budget,
        ),
        awaiting_user_input=False,
    )


def _rag_action(question: str = "晚餐报销需要什么材料？") -> ToolAction:
    return ToolAction(
        tool_name="rag_ask",
        arguments={
            "session_id": "session-40",
            "question": question,
        },
    )


def _citation(rank: int) -> Citation:
    return Citation(
        evidence_rank=rank,
        document_id=f"doc-{rank}",
        source_filename=f"制度{rank}.md",
        page_number=None,
        chunk_id=f"chunk-{rank}",
        snippet=f"证据{rank}",
    )


def test_controller_finishes_answered_result_with_citations() -> None:
    citation = _citation(1)

    async def fake_run_tool(
        action: ToolAction,
        remaining_attempts: int,
    ) -> RagAskExecution:
        return RagAskExecution(
            attempts=1,
            result=RagToolResult(
                status="answered",
                answer="需要审批记录和发票。",
                citations=[citation],
                detail=None,
            ),
            error=None,
        )

    current = asyncio.run(
        run_controlled_loop(
            _initial_state(),
            lambda context: _rag_action(),
            fake_run_tool,
        )
    )

    assert current.business_finding == "answered"
    assert current.stop_reason == "completed"
    assert current.citations == [citation]
    assert current.decision_rounds == 1
    assert current.tool_attempts == 1
    assert len(current.observations) == 1


def test_controller_accepts_async_decision_provider() -> None:
    async def decide(context: object) -> ToolAction:
        return _rag_action()

    async def fake_run_tool(
        action: ToolAction,
        remaining_attempts: int,
    ) -> RagAskExecution:
        return RagAskExecution(
            attempts=1,
            result=RagToolResult(
                status="answered",
                answer="需要发票。",
                citations=[_citation(1)],
                detail=None,
            ),
            error=None,
        )

    current = asyncio.run(
        run_controlled_loop(
            _initial_state(),
            decide,
            fake_run_tool,
        )
    )

    assert current.stop_reason == "completed"
    assert current.decision_rounds == 1


def test_controller_finishes_refused_result_as_insufficient() -> None:
    async def fake_run_tool(
        action: ToolAction,
        remaining_attempts: int,
    ) -> RagAskExecution:
        return RagAskExecution(
            attempts=1,
            result=RagToolResult(
                status="refused",
                answer=None,
                citations=[],
                detail="没有足够证据。",
            ),
            error=None,
        )

    current = asyncio.run(
        run_controlled_loop(
            _initial_state(),
            lambda context: _rag_action(),
            fake_run_tool,
        )
    )

    assert current.business_finding == "insufficient_evidence"
    assert current.stop_reason == "completed"
    assert current.citations == []


def test_controller_finishes_conflict_with_both_citations() -> None:
    citations = [_citation(1), _citation(2)]

    async def fake_run_tool(
        action: ToolAction,
        remaining_attempts: int,
    ) -> RagAskExecution:
        return RagAskExecution(
            attempts=1,
            result=RagToolResult(
                status="conflict",
                answer=None,
                citations=citations,
                detail="两份制度额度不同。",
            ),
            error=None,
        )

    current = asyncio.run(
        run_controlled_loop(
            _initial_state(),
            lambda context: _rag_action(),
            fake_run_tool,
        )
    )

    assert current.business_finding == "conflict_needs_review"
    assert current.stop_reason == "completed"
    assert current.citations == citations


def test_controller_stops_permission_denied_without_tool_attempt() -> None:
    runner_was_called = False

    async def fake_run_tool(
        action: ToolAction,
        remaining_attempts: int,
    ) -> RagAskExecution:
        nonlocal runner_was_called
        runner_was_called = True
        raise AssertionError("权限拒绝后不应调用执行器")

    current = asyncio.run(
        run_controlled_loop(
            _initial_state(),
            lambda context: ToolAction(
                tool_name="delete_document",
                arguments={"document_id": "doc-1"},
            ),
            fake_run_tool,
        )
    )

    assert runner_was_called is False
    assert current.business_finding == "unknown"
    assert current.stop_reason == "permission_denied"
    assert current.tool_attempts == 0
    assert current.remaining_budget.tool_attempts == 2
    assert current.observations[-1].error == "permission_denied"


def test_controller_stops_when_list_result_uses_last_tool_budget() -> None:
    decisions = 0

    def decide(context: object) -> ToolAction:
        nonlocal decisions
        decisions += 1
        return ToolAction(tool_name="list_documents", arguments={})

    async def fake_run_tool(
        action: ToolAction,
        remaining_attempts: int,
    ) -> DocumentListExecution:
        return DocumentListExecution(
            attempts=1,
            result=[],
            error=None,
        )

    current = asyncio.run(
        run_controlled_loop(
            _initial_state(tool_budget=1),
            decide,
            fake_run_tool,
        )
    )

    assert decisions == 1
    assert current.business_finding == "unresolved"
    assert current.stop_reason == "step_limit"
    assert current.tool_attempts == 1
    assert current.remaining_budget.tool_attempts == 0


def test_controller_allows_model_to_correct_invalid_arguments() -> None:
    decisions = 0
    runner_calls = 0

    def decide(context: object) -> ToolAction:
        nonlocal decisions
        decisions += 1
        if decisions == 1:
            return ToolAction(
                tool_name="rag_ask",
                arguments={"session_id": "session-40"},
            )
        return _rag_action()

    async def fake_run_tool(
        action: ToolAction,
        remaining_attempts: int,
    ) -> RagAskExecution:
        nonlocal runner_calls
        runner_calls += 1
        return RagAskExecution(
            attempts=1,
            result=RagToolResult(
                status="answered",
                answer="需要审批记录和发票。",
                citations=[_citation(1)],
                detail=None,
            ),
            error=None,
        )

    current = asyncio.run(
        run_controlled_loop(
            _initial_state(
                decision_budget=2,
                tool_budget=1,
            ),
            decide,
            fake_run_tool,
        )
    )

    assert decisions == 2
    assert runner_calls == 1
    assert current.business_finding == "answered"
    assert current.stop_reason == "completed"
    assert current.decision_rounds == 2
    assert current.tool_attempts == 1
    assert [item.error for item in current.observations] == [
        "invalid_arguments",
        None,
    ]


def test_controller_preserves_timeout_attempt_count() -> None:
    async def fake_run_tool(
        action: ToolAction,
        remaining_attempts: int,
    ) -> RagAskExecution:
        return RagAskExecution(
            attempts=2,
            result=None,
            error="timeout",
        )

    current = asyncio.run(
        run_controlled_loop(
            _initial_state(tool_budget=2),
            lambda context: _rag_action(),
            fake_run_tool,
        )
    )

    assert current.business_finding == "unknown"
    assert current.stop_reason == "timeout"
    assert current.tool_attempts == 2
    assert current.remaining_budget.tool_attempts == 0


def test_controller_waits_before_model_call_when_user_data_missing() -> None:
    model_was_called = False
    runner_was_called = False

    def decide(context: object) -> ToolAction:
        nonlocal model_was_called
        model_was_called = True
        raise AssertionError("缺少用户资料时不应调用模型")

    async def fake_run_tool(
        action: ToolAction,
        remaining_attempts: int,
    ) -> RagAskExecution:
        nonlocal runner_was_called
        runner_was_called = True
        raise AssertionError("缺少用户资料时不应调用工具")

    current = asyncio.run(
        run_controlled_loop(
            _initial_state(decision_budget=0),
            decide,
            fake_run_tool,
            missing_user_fields=["审批状态"],
        )
    )

    assert model_was_called is False
    assert runner_was_called is False
    assert current.business_finding == "unresolved"
    assert current.stop_reason == "awaiting_user_input"
    assert current.awaiting_user_input is True


def test_controller_stops_before_model_when_decision_budget_is_zero() -> None:
    model_was_called = False

    def decide(context: object) -> ToolAction:
        nonlocal model_was_called
        model_was_called = True
        raise AssertionError("决策预算耗尽时不应调用模型")

    async def fake_run_tool(
        action: ToolAction,
        remaining_attempts: int,
    ) -> RagAskExecution:
        raise AssertionError("决策预算耗尽时不应调用工具")

    current = asyncio.run(
        run_controlled_loop(
            _initial_state(decision_budget=0),
            decide,
            fake_run_tool,
        )
    )

    assert model_was_called is False
    assert current.business_finding == "unresolved"
    assert current.stop_reason == "decision_limit"
