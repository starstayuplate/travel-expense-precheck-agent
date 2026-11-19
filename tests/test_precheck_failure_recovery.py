from collections import deque
from collections.abc import Coroutine
from pathlib import Path
from typing import Any, TypeVar

import pytest

from app.models.failure_recovery import (
    ExecutionObservation,
    FailureRecoveryState,
    RecoverableOperation,
    RecoveryDecision,
    StatusObservation,
)
from app.services.failure_recovery import (
    guard_candidate_action,
    load_recovery_checkpoint,
    plan_recovery_action,
    record_execution,
    record_human_resolution,
    run_recovery_workflow,
    save_recovery_checkpoint,
)
from scripts.precheck_failure_recovery_compare import build_comparison_report


T = TypeVar("T")


def _run_immediate(coroutine: Coroutine[Any, Any, T]) -> T:
    """Drive the zero-I/O scripted coroutine without a Windows socket loop."""

    try:
        coroutine.send(None)
    except StopIteration as stopped:
        return stopped.value
    raise AssertionError("脚本端口不应挂起到真实异步I/O")


def _state(
    tool_name: str = "create_expense_draft",
    risk: str = "idempotent_write",
) -> FailureRecoveryState:
    return FailureRecoveryState(
        task_id="precheck-task-001",
        operation=RecoverableOperation(
            tool_name=tool_name,
            operation_id="operation-001",
            risk=risk,
        ),
    )


class ScriptedPort:
    def __init__(
        self,
        executions: list[ExecutionObservation],
        statuses: list[StatusObservation],
    ) -> None:
        self.executions = deque(executions)
        self.statuses = deque(statuses)
        self.calls: list[tuple[str, str]] = []

    async def execute(self, operation_id: str) -> ExecutionObservation:
        self.calls.append(("execute", operation_id))
        return self.executions.popleft()

    async def check_status(self, operation_id: str) -> StatusObservation:
        self.calls.append(("check_status", operation_id))
        return self.statuses.popleft()


def test_timeout_checks_status_before_returning_completed_result() -> None:
    port = ScriptedPort(
        [ExecutionObservation(outcome="timeout")],
        [StatusObservation(outcome="completed", result="draft-123")],
    )

    result = _run_immediate(run_recovery_workflow(_state(), port))

    assert result.phase == "completed"
    assert result.result == "draft-123"
    assert result.execution_attempts == 1
    assert result.status_checks == 1
    assert port.calls == [
        ("execute", "operation-001"),
        ("check_status", "operation-001"),
    ]


def test_not_started_status_allows_one_bounded_retry() -> None:
    port = ScriptedPort(
        [
            ExecutionObservation(outcome="timeout"),
            ExecutionObservation(outcome="succeeded", result="draft-456"),
        ],
        [StatusObservation(outcome="not_started")],
    )

    result = _run_immediate(run_recovery_workflow(_state(), port))

    assert result.phase == "completed"
    assert result.execution_attempts == 2
    assert result.status_checks == 1
    assert port.calls[1][0] == "check_status"
    assert {operation_id for _, operation_id in port.calls} == {
        "operation-001"
    }


def test_unknown_non_idempotent_write_requires_human() -> None:
    port = ScriptedPort(
        [ExecutionObservation(outcome="timeout")],
        [StatusObservation(outcome="unknown")],
    )

    result = _run_immediate(
        run_recovery_workflow(
            _state("submit_expense", "non_idempotent_write"),
            port,
        )
    )

    assert result.phase == "awaiting_human"
    assert result.execution_attempts == 1
    assert len([call for call in port.calls if call[0] == "execute"]) == 1
    assert "禁止自动重复执行" in (result.human_reason or "")


def test_human_can_confirm_completed_or_abort() -> None:
    port = ScriptedPort(
        [ExecutionObservation(outcome="timeout")],
        [StatusObservation(outcome="unknown")],
    )
    waiting = _run_immediate(
        run_recovery_workflow(
            _state("submit_expense", "non_idempotent_write"),
            port,
        )
    )

    completed = record_human_resolution(
        waiting,
        "confirmed_completed",
        result="人工核验回执：expense-789",
    )
    assert completed.phase == "completed"
    assert completed.result == "人工核验回执：expense-789"

    aborted = record_human_resolution(waiting, "abort")
    assert aborted.phase == "failed"
    assert aborted.last_error == "human_aborted"


def test_checkpoint_resume_after_timeout_does_not_repeat_execution(
    tmp_path: Path,
) -> None:
    timed_out = record_execution(
        _state("submit_expense", "non_idempotent_write"),
        ExecutionObservation(outcome="timeout"),
    )
    # The managed Windows sandbox permits writes but can reject atomic rename
    # in pytest's package-owned temp root.  Keep this fixture in the workspace.
    checkpoint = Path(".tmp") / f"{tmp_path.name}-recovery.json"
    try:
        save_recovery_checkpoint(timed_out, checkpoint)

        restored = load_recovery_checkpoint(checkpoint)
        assert plan_recovery_action(restored).action == "check_status"
        port = ScriptedPort(
            [],
            [StatusObservation(outcome="completed", result="expense-999")],
        )

        result = _run_immediate(run_recovery_workflow(restored, port))

        assert result.phase == "completed"
        assert result.execution_attempts == 1
        assert port.calls == [("check_status", "operation-001")]
    finally:
        checkpoint.unlink(missing_ok=True)


def test_model_candidate_cannot_skip_status_lookup() -> None:
    timed_out = record_execution(
        _state("submit_expense", "non_idempotent_write"),
        ExecutionObservation(outcome="timeout"),
    )

    with pytest.raises(ValueError, match="当前只能check_status"):
        guard_candidate_action(
            timed_out,
            RecoveryDecision(
                action="execute",
                reason_code="model_requested_blind_retry",
            ),
        )


def test_tool_risk_is_program_owned() -> None:
    with pytest.raises(ValueError, match="程序内置映射"):
        RecoverableOperation(
            tool_name="submit_expense",
            operation_id="operation-002",
            risk="read_only",
        )


def test_fixed_workflow_and_controlled_agent_share_safety_kernel() -> None:
    fixed_port = ScriptedPort(
        [ExecutionObservation(outcome="timeout")],
        [StatusObservation(outcome="completed", result="draft-fixed")],
    )
    fixed = _run_immediate(run_recovery_workflow(_state(), fixed_port))

    decisions: list[str] = []

    def candidate(state: FailureRecoveryState) -> RecoveryDecision:
        decision = plan_recovery_action(state)
        decisions.append(decision.action)
        return decision

    agent_port = ScriptedPort(
        [ExecutionObservation(outcome="timeout")],
        [StatusObservation(outcome="completed", result="draft-agent")],
    )
    agent = _run_immediate(
        run_recovery_workflow(
            _state(),
            agent_port,
            candidate_provider=candidate,
        )
    )

    assert fixed.phase == agent.phase == "completed"
    assert fixed_port.calls == agent_port.calls
    assert decisions == ["execute", "check_status"]


def test_precheck_comparison_keeps_equal_result_without_agent_claim() -> None:
    report = build_comparison_report()
    aggregate = report["aggregate"]
    fixed = aggregate["fixed_workflow"]
    agent = aggregate["controlled_agent"]

    assert fixed["expected_phase_matches"] == 7
    assert agent["expected_phase_matches"] == 7
    assert fixed["unsafe_non_idempotent_reexecutions"] == 0
    assert agent["unsafe_non_idempotent_reexecutions"] == 0
    assert aggregate["same_external_call_sequence_count"] == 7
    assert aggregate["unsafe_agent_candidate_blocked"] is True
    assert agent["candidate_decisions"] > fixed["candidate_decisions"]
    assert report["decision"]["agent_net_benefit_proven"] is False

