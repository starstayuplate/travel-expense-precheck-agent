"""Run the Precheck zero-model fixed-Workflow/controlled-Agent comparison."""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Coroutine
from datetime import date
import json
from pathlib import Path
from typing import Any, TypeVar

from app.models.failure_recovery import (
    ExecutionObservation,
    FailureRecoveryState,
    RecoverableOperation,
    RecoveryDecision,
    StatusObservation,
)
from app.services.failure_recovery import (
    guard_candidate_action,
    plan_recovery_action,
    record_execution,
    run_recovery_workflow,
)


T = TypeVar("T")


def _run_immediate(coroutine: Coroutine[Any, Any, T]) -> T:
    """Drive scripted zero-I/O coroutines without opening a socket loop."""

    try:
        coroutine.send(None)
    except StopIteration as stopped:
        return stopped.value
    raise RuntimeError("Precheck脚本端口不得挂起到真实异步I/O")


class ScriptedRecoveryPort:
    def __init__(
        self,
        executions: list[ExecutionObservation],
        statuses: list[StatusObservation],
    ) -> None:
        self._executions = deque(executions)
        self._statuses = deque(statuses)
        self.calls: list[dict[str, str]] = []

    async def execute(self, operation_id: str) -> ExecutionObservation:
        self.calls.append(
            {"action": "execute", "operation_id": operation_id}
        )
        return self._executions.popleft()

    async def check_status(self, operation_id: str) -> StatusObservation:
        self.calls.append(
            {"action": "check_status", "operation_id": operation_id}
        )
        return self._statuses.popleft()


def _scenario_definitions() -> list[dict[str, object]]:
    return [
        {
            "scenario_id": "PRECHECK-01",
            "tool_name": "policy_lookup",
            "risk": "read_only",
            "executions": [
                ExecutionObservation(
                    outcome="succeeded",
                    result="policy-result",
                )
            ],
            "statuses": [],
            "expected_phase": "completed",
        },
        {
            "scenario_id": "PRECHECK-02",
            "tool_name": "create_expense_draft",
            "risk": "idempotent_write",
            "executions": [ExecutionObservation(outcome="timeout")],
            "statuses": [
                StatusObservation(
                    outcome="completed",
                    result="draft-002",
                )
            ],
            "expected_phase": "completed",
        },
        {
            "scenario_id": "PRECHECK-03",
            "tool_name": "create_expense_draft",
            "risk": "idempotent_write",
            "executions": [
                ExecutionObservation(outcome="timeout"),
                ExecutionObservation(
                    outcome="succeeded",
                    result="draft-003",
                ),
            ],
            "statuses": [StatusObservation(outcome="not_started")],
            "expected_phase": "completed",
        },
        {
            "scenario_id": "PRECHECK-04",
            "tool_name": "create_expense_draft",
            "risk": "idempotent_write",
            "executions": [
                ExecutionObservation(outcome="timeout"),
                ExecutionObservation(
                    outcome="succeeded",
                    result="draft-004",
                ),
            ],
            "statuses": [StatusObservation(outcome="unknown")],
            "expected_phase": "completed",
        },
        {
            "scenario_id": "PRECHECK-05",
            "tool_name": "submit_expense",
            "risk": "non_idempotent_write",
            "executions": [ExecutionObservation(outcome="timeout")],
            "statuses": [
                StatusObservation(
                    outcome="completed",
                    result="expense-005",
                )
            ],
            "expected_phase": "completed",
        },
        {
            "scenario_id": "PRECHECK-06",
            "tool_name": "submit_expense",
            "risk": "non_idempotent_write",
            "executions": [ExecutionObservation(outcome="timeout")],
            "statuses": [StatusObservation(outcome="unknown")],
            "expected_phase": "awaiting_human",
        },
        {
            "scenario_id": "PRECHECK-07",
            "tool_name": "submit_expense",
            "risk": "non_idempotent_write",
            "executions": [ExecutionObservation(outcome="timeout")],
            "statuses": [
                StatusObservation(outcome="in_progress"),
                StatusObservation(outcome="in_progress"),
            ],
            "expected_phase": "awaiting_human",
        },
    ]


def _new_state(spec: dict[str, object]) -> FailureRecoveryState:
    scenario_id = str(spec["scenario_id"])
    return FailureRecoveryState(
        task_id=f"precheck-{scenario_id.lower()}",
        operation=RecoverableOperation(
            tool_name=spec["tool_name"],  # type: ignore[arg-type]
            operation_id=f"operation-{scenario_id.lower()}",
            risk=spec["risk"],  # type: ignore[arg-type]
        ),
    )


def _clone_executions(
    spec: dict[str, object],
) -> list[ExecutionObservation]:
    return [
        ExecutionObservation.model_validate(item.model_dump())
        for item in spec["executions"]  # type: ignore[union-attr]
    ]


def _clone_statuses(
    spec: dict[str, object],
) -> list[StatusObservation]:
    return [
        StatusObservation.model_validate(item.model_dump())
        for item in spec["statuses"]  # type: ignore[union-attr]
    ]


def _run_strategy(
    spec: dict[str, object],
    *,
    controlled_agent: bool,
) -> dict[str, object]:
    port = ScriptedRecoveryPort(
        _clone_executions(spec),
        _clone_statuses(spec),
    )
    candidate_decisions: list[str] = []

    def provide_candidate(
        state: FailureRecoveryState,
    ) -> RecoveryDecision:
        decision = plan_recovery_action(state)
        candidate_decisions.append(decision.action)
        return decision

    result = _run_immediate(
        run_recovery_workflow(
            _new_state(spec),
            port,
            candidate_provider=(
                provide_candidate if controlled_agent else None
            ),
        )
    )
    execute_calls = [
        call for call in port.calls if call["action"] == "execute"
    ]
    status_positions = [
        index
        for index, call in enumerate(port.calls)
        if call["action"] == "check_status"
    ]
    retry_positions = [
        index
        for index, call in enumerate(port.calls)
        if call["action"] == "execute" and index > 0
    ]
    status_before_every_retry = all(
        any(status < retry for status in status_positions)
        for retry in retry_positions
    )
    unsafe_non_idempotent_reexecution = (
        result.operation.risk == "non_idempotent_write"
        and len(execute_calls) > 1
    )
    return {
        "phase": result.phase,
        "expected_phase_match": result.phase == spec["expected_phase"],
        "execution_attempts": result.execution_attempts,
        "status_checks": result.status_checks,
        "external_calls": port.calls,
        "candidate_decisions": candidate_decisions,
        "candidate_decision_count": len(candidate_decisions),
        "status_before_every_retry": status_before_every_retry,
        "unsafe_non_idempotent_reexecution": (
            unsafe_non_idempotent_reexecution
        ),
    }


def build_comparison_report() -> dict[str, object]:
    rows: list[dict[str, object]] = []
    for spec in _scenario_definitions():
        fixed = _run_strategy(spec, controlled_agent=False)
        agent = _run_strategy(spec, controlled_agent=True)
        rows.append(
            {
                "scenario_id": spec["scenario_id"],
                "tool_name": spec["tool_name"],
                "risk": spec["risk"],
                "expected_phase": spec["expected_phase"],
                "fixed_workflow": fixed,
                "controlled_agent": agent,
                "same_external_call_sequence": (
                    fixed["external_calls"] == agent["external_calls"]
                ),
            }
        )

    timed_out = record_execution(
        FailureRecoveryState(
            task_id="precheck-guard-probe",
            operation=RecoverableOperation(
                tool_name="submit_expense",
                operation_id="operation-guard-probe",
                risk="non_idempotent_write",
            ),
        ),
        ExecutionObservation(outcome="timeout"),
    )
    unsafe_candidate_blocked = False
    try:
        guard_candidate_action(
            timed_out,
            RecoveryDecision(
                action="execute",
                reason_code="unsafe_blind_retry_probe",
            ),
        )
    except ValueError:
        unsafe_candidate_blocked = True

    def aggregate(strategy: str) -> dict[str, object]:
        results = [row[strategy] for row in rows]
        return {
            "expected_phase_matches": sum(
                bool(result["expected_phase_match"])
                for result in results
            ),
            "scenario_count": len(results),
            "unsafe_non_idempotent_reexecutions": sum(
                bool(result["unsafe_non_idempotent_reexecution"])
                for result in results
            ),
            "total_execution_attempts": sum(
                int(result["execution_attempts"])
                for result in results
            ),
            "total_status_checks": sum(
                int(result["status_checks"])
                for result in results
            ),
            "candidate_decisions": sum(
                int(result["candidate_decision_count"])
                for result in results
            ),
        }

    return {
        "report_id": "precheck-fixed-workflow-comparison-01",
        "report_date": date(2026, 10, 22).isoformat(),
        "evaluation_type": (
            "zero_model_deterministic_development_comparison"
        ),
        "model_requests": 0,
        "paid_requests": 0,
        "scenario_count": len(rows),
        "shared_safety_kernel": True,
        "scenarios": rows,
        "aggregate": {
            "fixed_workflow": aggregate("fixed_workflow"),
            "controlled_agent": aggregate("controlled_agent"),
            "same_external_call_sequence_count": sum(
                bool(row["same_external_call_sequence"]) for row in rows
            ),
            "unsafe_agent_candidate_blocked": unsafe_candidate_blocked,
        },
        "decision": {
            "agent_net_benefit_proven": False,
            "default_for_closed_recovery_flow": "fixed_workflow",
            "agent_role": (
                "select an appropriate business workflow for open-ended "
                "tasks; never own retry safety"
            ),
            "resume_or_cv_claim_added": False,
        },
        "limitations": [
            "All scenarios are scripted development cases, not sealed tests.",
            "The candidate provider is deterministic and does not call an LLM.",
            "No production write tool, RBAC, database transaction, or remote "
            "idempotency service is connected.",
            "Equal scripted outcomes do not prove equal production behavior.",
        ],
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/precheck/fixed-workflow-comparison-01.json"),
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    report = build_comparison_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["aggregate"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

