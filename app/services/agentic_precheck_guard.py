"""Revalidate a PRECHECK-AGENT-01 candidate selection against current state."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

from app.models.agentic_precheck_action import (
    CandidateSelection,
    PrecheckCandidateAction,
)
from app.models.agentic_precheck_state import AgenticPrecheckState
from app.services.agentic_precheck_candidates import (
    enumerate_agentic_precheck_candidates,
)


CandidateGuardError = Literal[
    "stale_state",
    "unknown_candidate",
    "invalid_reason",
]


class CandidateGuardDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    allowed: bool
    error: CandidateGuardError | None = None
    reason_code: str
    candidate: PrecheckCandidateAction | None = None

    @model_validator(mode="after")
    def validate_decision(self) -> Self:
        if self.allowed:
            if self.error is not None or self.candidate is None:
                raise ValueError("允许的选择必须包含候选且不能包含错误")
        elif self.error is None or self.candidate is not None:
            raise ValueError("拒绝的选择必须包含错误且不能返回候选")
        return self


def _deny(
    error: CandidateGuardError,
    reason_code: str,
) -> CandidateGuardDecision:
    return CandidateGuardDecision(
        allowed=False,
        error=error,
        reason_code=reason_code,
    )


def guard_agentic_precheck_selection(
    state: AgenticPrecheckState,
    selection: CandidateSelection,
) -> CandidateGuardDecision:
    """Regenerate current candidates before accepting the Agent choice."""

    if selection.observed_state_version != state.state_version:
        return _deny("stale_state", "selection_observed_stale_state")

    snapshot = enumerate_agentic_precheck_candidates(state)
    candidate = next(
        (
            item
            for item in snapshot.candidates
            if item.candidate_id == selection.candidate_id
        ),
        None,
    )
    if candidate is None:
        return _deny("unknown_candidate", "candidate_not_in_current_snapshot")
    if selection.reason_code not in candidate.allowed_reason_codes:
        return _deny("invalid_reason", "reason_not_allowed_for_candidate")
    return CandidateGuardDecision(
        allowed=True,
        reason_code="candidate_revalidated",
        candidate=candidate,
    )
