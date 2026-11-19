import pytest
from pydantic import ValidationError

from app.models.stability import StabilityPolicy


def test_rejects_action_limit_above_global_limit() -> None:
    with pytest.raises(ValidationError):
        StabilityPolicy(
            max_tool_attempts=1,
            max_attempts_per_action=2,
        )


def test_rejects_rag_timeout_above_total_timeout() -> None:
    with pytest.raises(ValidationError):
        StabilityPolicy(
            rag_timeout_seconds=35,
            total_timeout_seconds=30,
        )


def test_rejects_metadata_timeout_above_total_timeout() -> None:
    with pytest.raises(ValidationError):
        StabilityPolicy(
            metadata_timeout_seconds=40,
            total_timeout_seconds=30,
        )


def test_default_policy_matches_v1_design() -> None:
    policy = StabilityPolicy()

    assert policy.max_tool_attempts == 5
    assert policy.max_attempts_per_action == 2
    assert policy.max_decision_rounds == 8
    assert policy.rag_timeout_seconds == 35.0
    assert policy.metadata_timeout_seconds == 5.0
    assert policy.total_timeout_seconds == 120.0


def test_rejects_non_positive_limits() -> None:
    with pytest.raises(ValidationError):
        StabilityPolicy(max_tool_attempts=0)

    with pytest.raises(ValidationError):
        StabilityPolicy(rag_timeout_seconds=0)
