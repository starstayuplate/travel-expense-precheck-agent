import pytest

from app.services.clarification import (
    CLARIFICATION_QUESTION,
    InMemoryAgentSessionRegistry,
    clarification_question_for,
)


@pytest.mark.parametrize(
    "question",
    [
        "那需要向谁申请？",
        "这个应该怎么办？",
        "它需要哪些材料？",
        "上述规定是否适用？",
    ],
)
def test_new_session_ambiguous_reference_needs_clarification(
    question: str,
) -> None:
    assert clarification_question_for(
        question,
        has_prior_turn=False,
    ) == CLARIFICATION_QUESTION


def test_explicit_question_does_not_need_clarification() -> None:
    assert clarification_question_for(
        "年假需要向谁申请？",
        has_prior_turn=False,
    ) is None


def test_prior_turn_allows_rag_to_resolve_reference() -> None:
    assert clarification_question_for(
        "那需要向谁申请？",
        has_prior_turn=True,
    ) is None


def test_session_registry_is_separated_by_mode_and_session() -> None:
    registry = InMemoryAgentSessionRegistry(max_sessions=2)
    registry.mark_prior_turn(
        mode="live",
        session_id="session-1",
    )

    assert registry.has_prior_turn(
        mode="live",
        session_id="session-1",
    ) is True
    assert registry.has_prior_turn(
        mode="demo",
        session_id="session-1",
    ) is False
    assert registry.has_prior_turn(
        mode="live",
        session_id="session-2",
    ) is False


def test_session_registry_evicts_oldest_entry() -> None:
    registry = InMemoryAgentSessionRegistry(max_sessions=1)
    registry.mark_prior_turn(mode="live", session_id="old")
    registry.mark_prior_turn(mode="live", session_id="new")

    assert registry.has_prior_turn(
        mode="live",
        session_id="old",
    ) is False
    assert registry.has_prior_turn(
        mode="live",
        session_id="new",
    ) is True
