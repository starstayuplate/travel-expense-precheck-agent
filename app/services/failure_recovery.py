"""Precheck deterministic timeout lookup, bounded retry and human boundary."""

from collections.abc import Awaitable, Callable
from inspect import isawaitable
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from app.models.failure_recovery import (
    ExecutionObservation,
    FailureRecoveryCheckpoint,
    FailureRecoveryState,
    HumanResolution,
    RecoveryActionName,
    RecoveryDecision,
    RecoveryEvent,
    StatusObservation,
)


class RecoveryPort(Protocol):
    async def execute(self, operation_id: str) -> ExecutionObservation: ...

    async def check_status(self, operation_id: str) -> StatusObservation: ...


CandidateProvider = Callable[
    [FailureRecoveryState],
    RecoveryDecision | Awaitable[RecoveryDecision],
]


def plan_recovery_action(state: FailureRecoveryState) -> RecoveryDecision:
    """Return the only safe next action for the current phase."""

    if state.phase in {"ready", "ready_to_retry"}:
        return RecoveryDecision(
            action="execute",
            reason_code=(
                "initial_execution"
                if state.phase == "ready"
                else "status_confirmed_retry_safe"
            ),
        )
    if state.phase == "checking_status":
        return RecoveryDecision(
            action="check_status",
            reason_code="timeout_requires_status_lookup",
        )
    if state.phase == "awaiting_human":
        return RecoveryDecision(
            action="await_human",
            reason_code="automatic_recovery_not_provably_safe",
        )
    return RecoveryDecision(
        action="stop",
        reason_code="terminal_state",
    )


def guard_candidate_action(
    state: FailureRecoveryState,
    candidate: RecoveryDecision,
) -> RecoveryDecision:
    """Prevent a model or caller from bypassing the recovery policy."""

    expected = plan_recovery_action(state)
    if candidate.action != expected.action:
        raise ValueError(
            "候选动作不符合确定性恢复策略："
            f"当前只能{expected.action}，不能{candidate.action}"
        )
    return candidate


def _append_event(
    state: FailureRecoveryState,
    *,
    event_type: str,
    outcome: str,
) -> FailureRecoveryState:
    payload = state.model_dump()
    payload["events"] = [
        *state.events,
        RecoveryEvent(
            sequence=len(state.events) + 1,
            event_type=event_type,
            outcome=outcome,
            execution_attempts=payload["execution_attempts"],
            status_checks=payload["status_checks"],
        ),
    ]
    return FailureRecoveryState.model_validate(payload)


def record_execution(
    state: FailureRecoveryState,
    observation: ExecutionObservation,
) -> FailureRecoveryState:
    if plan_recovery_action(state).action != "execute":
        raise ValueError("当前阶段不能执行操作")

    payload = state.model_dump()
    payload["execution_attempts"] += 1
    payload["human_reason"] = None

    if observation.outcome == "succeeded":
        payload["phase"] = "completed"
        payload["result"] = observation.result
        payload["last_error"] = None
    else:
        # A timeout or unavailable response does not prove that a write failed.
        # The same operation_id must be checked before any retry is considered.
        payload["phase"] = "checking_status"
        payload["result"] = None
        payload["last_error"] = observation.outcome

    updated = FailureRecoveryState.model_validate(payload)
    return _append_event(
        updated,
        event_type="execution_recorded",
        outcome=observation.outcome,
    )


def _manual_review(
    payload: dict[str, object],
    *,
    reason: str,
    error: str,
) -> None:
    payload["phase"] = "awaiting_human"
    payload["human_reason"] = reason
    payload["last_error"] = error


def record_status(
    state: FailureRecoveryState,
    observation: StatusObservation,
) -> FailureRecoveryState:
    if plan_recovery_action(state).action != "check_status":
        raise ValueError("当前阶段不能回查状态")

    payload = state.model_dump()
    payload["status_checks"] += 1
    checks = int(payload["status_checks"])
    attempts = int(payload["execution_attempts"])

    if observation.outcome == "completed":
        payload["phase"] = "completed"
        payload["result"] = observation.result
        payload["last_error"] = None
        payload["human_reason"] = None
    elif observation.outcome == "not_started":
        if attempts < state.max_execution_attempts:
            payload["phase"] = "ready_to_retry"
            payload["last_error"] = None
            payload["human_reason"] = None
        else:
            payload["phase"] = "failed"
            payload["last_error"] = "status_unknown"
            payload["human_reason"] = None
    elif observation.outcome == "in_progress":
        if checks < state.max_status_checks:
            payload["phase"] = "checking_status"
            payload["last_error"] = "status_in_progress"
            payload["human_reason"] = None
        else:
            _manual_review(
                payload,
                reason="操作仍在处理中，自动回查预算已耗尽",
                error="status_in_progress",
            )
    elif (
        state.operation.risk in {"read_only", "idempotent_write"}
        and attempts < state.max_execution_attempts
    ):
        payload["phase"] = "ready_to_retry"
        payload["last_error"] = "status_unknown"
        payload["human_reason"] = None
    elif state.operation.risk == "non_idempotent_write":
        _manual_review(
            payload,
            reason="非幂等写操作状态未知，禁止自动重复执行",
            error="status_unknown",
        )
    else:
        payload["phase"] = "failed"
        payload["last_error"] = "status_unknown"
        payload["human_reason"] = None

    updated = FailureRecoveryState.model_validate(payload)
    return _append_event(
        updated,
        event_type="status_recorded",
        outcome=observation.outcome,
    )


def record_human_resolution(
    state: FailureRecoveryState,
    resolution: HumanResolution,
    *,
    result: str | None = None,
) -> FailureRecoveryState:
    if state.phase != "awaiting_human":
        raise ValueError("当前任务不在等待人工确认状态")

    payload = state.model_dump()
    payload["human_reason"] = None
    if resolution == "confirmed_completed":
        if not result or not result.strip():
            raise ValueError("确认已完成时必须提供人工核验回执")
        payload["phase"] = "completed"
        payload["result"] = result.strip()
        payload["last_error"] = None
    elif resolution == "confirmed_not_started":
        if state.execution_attempts >= state.max_execution_attempts:
            raise ValueError("执行尝试预算已耗尽，不能再次执行")
        payload["phase"] = "ready_to_retry"
        payload["result"] = None
        payload["last_error"] = None
    else:
        payload["phase"] = "failed"
        payload["result"] = None
        payload["last_error"] = "human_aborted"

    updated = FailureRecoveryState.model_validate(payload)
    return _append_event(
        updated,
        event_type="human_resolution_recorded",
        outcome=resolution,
    )


async def run_recovery_workflow(
    state: FailureRecoveryState,
    port: RecoveryPort,
    *,
    candidate_provider: CandidateProvider | None = None,
    on_transition: Callable[[FailureRecoveryState], None] | None = None,
) -> FailureRecoveryState:
    """Run until terminal or human input is required.

    Without ``candidate_provider`` this is a fixed deterministic Workflow.
    With one, it is a controlled-Agent path: the provider may propose the next
    action, but the same program guard owns safety and retry eligibility.
    """

    current = state
    while True:
        expected = plan_recovery_action(current)
        if expected.action in {"stop", "await_human"}:
            return current
        if candidate_provider is not None:
            candidate = candidate_provider(current)
            if isawaitable(candidate):
                candidate = await candidate
            guard_candidate_action(current, candidate)  # type: ignore[arg-type]
        action: RecoveryActionName = expected.action
        if action == "execute":
            current = record_execution(
                current,
                await port.execute(current.operation.operation_id),
            )
        else:
            current = record_status(
                current,
                await port.check_status(current.operation.operation_id),
            )
        if on_transition is not None:
            on_transition(current)


def save_recovery_checkpoint(
    state: FailureRecoveryState,
    path: Path,
) -> None:
    """Persist one state atomically; intended for an isolated teaching demo."""

    if path.suffix.lower() != ".json":
        raise ValueError("恢复Checkpoint必须使用JSON文件")
    resolved = path.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = FailureRecoveryCheckpoint(state=state)
    temporary = resolved.with_name(
        f".{resolved.name}.{uuid4().hex}.tmp"
    )
    try:
        temporary.write_text(
            checkpoint.model_dump_json(indent=2),
            encoding="utf-8",
        )
        temporary.replace(resolved)
    finally:
        temporary.unlink(missing_ok=True)


def load_recovery_checkpoint(path: Path) -> FailureRecoveryState:
    checkpoint = FailureRecoveryCheckpoint.model_validate_json(
        path.resolve().read_text(encoding="utf-8")
    )
    return checkpoint.state

