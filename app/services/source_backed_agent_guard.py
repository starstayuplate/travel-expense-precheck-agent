"""Revalidate a V2 Agent selection against the current safe action set."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

from app.models.source_backed_agent_action import (
    SourceBackedCandidateAction,
    SourceBackedCandidateSelection,
)
from app.models.source_backed_agent_state import SourceBackedAgentState
from app.models.source_backed_rule_catalog import SourceBackedRuleCatalog
from app.services.source_backed_agent_candidates import (
    enumerate_source_backed_agent_candidates,
)


SourceBackedGuardError = Literal[
    "stale_state",
    "unknown_candidate",
    "invalid_reason",
]


class SourceBackedGuardDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    allowed: bool
    error: SourceBackedGuardError | None = None
    reason_code: str
    candidate: SourceBackedCandidateAction | None = None

    @model_validator(mode="after")
    def validate_decision(self) -> Self:
        if self.allowed:
            if self.error is not None or self.candidate is None:
                raise ValueError("允许的选择必须返回候选且不能包含错误")
        elif self.error is None or self.candidate is not None:
            raise ValueError("拒绝的选择必须包含错误且不能返回候选")
        return self


def guard_source_backed_agent_selection(
    state: SourceBackedAgentState,
    selection: SourceBackedCandidateSelection,
    *,
    catalog: SourceBackedRuleCatalog,
) -> SourceBackedGuardDecision:
    """Accept only a current, host-enumerated candidate and allowed reason."""

    if selection.observed_state_version != state.state_version:
        return _deny("stale_state", "selection_observed_stale_state")
    snapshot = enumerate_source_backed_agent_candidates(
        state,
        catalog=catalog,
    )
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
    return SourceBackedGuardDecision(
        allowed=True,
        reason_code="candidate_revalidated",
        candidate=candidate,
    )


def _deny(
    error: SourceBackedGuardError,
    reason_code: str,
) -> SourceBackedGuardDecision:
    return SourceBackedGuardDecision(
        allowed=False,
        error=error,
        reason_code=reason_code,
    )
