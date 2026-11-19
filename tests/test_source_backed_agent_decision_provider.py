from types import SimpleNamespace

import pytest

from app.models.source_backed_agent_action import (
    SourceBackedCandidateAction,
    SourceBackedCandidateSet,
)
from app.models.source_backed_agent_loop import (
    SourceBackedAgentDecisionContext,
    SourceBackedWorkItemDecisionSummary,
)
from app.services.openai_decision_provider import DecisionProviderError
from app.services.source_backed_agent_decision_provider import (
    DeterministicSourceBackedDecisionProvider,
    OpenAISourceBackedDecisionProvider,
)


def _run_immediate(coroutine):
    try:
        coroutine.send(None)
    except StopIteration as stopped:
        return stopped.value
    coroutine.close()
    raise AssertionError("假模型决策不应挂起等待外部I/O")


def _candidate(
    digit: str,
    work_item_id: str,
    *,
    reasons=("advance_unblocked_item",),
) -> SourceBackedCandidateAction:
    return SourceBackedCandidateAction(
        candidate_id=f"source-cand-{digit * 24}",
        task_id="PRECHECK-V2-AGENT-CASE",
        state_version=7,
        action_type="lookup_policy",
        target_work_item_ids=(work_item_id,),
        policy_purpose="material_requirements",
        requested_rule_ids=(f"RULE-{digit.upper()}",),
        allowed_reason_codes=reasons,
    )


def _context() -> SourceBackedAgentDecisionContext:
    candidates = (
        _candidate("a", "ITEM-RAIL-01"),
        _candidate(
            "b",
            "ITEM-HOTEL-01",
            reasons=(
                "advance_unblocked_item",
                "resolve_governance_block",
            ),
        ),
    )
    summaries = tuple(
        SourceBackedWorkItemDecisionSummary(
            work_item_id=work_item_id,
            category=category,
            adjustment_status="not_applicable",
            disposition="active",
            remaining_policy_lookups=2,
        )
        for work_item_id, category in (
            ("ITEM-RAIL-01", "transport"),
            ("ITEM-HOTEL-01", "lodging"),
            ("ITEM-MEAL-01", "meals"),
            ("ITEM-TAXI-01", "local_transport"),
        )
    )
    return SourceBackedAgentDecisionContext(
        task_id="PRECHECK-V2-AGENT-CASE",
        task_status="active",
        state_version=7,
        decision_round=3,
        work_items=summaries,
        candidate_snapshot=SourceBackedCandidateSet(
            task_id="PRECHECK-V2-AGENT-CASE",
            state_version=7,
            candidates=candidates,
        ),
        remaining_decisions=29,
        remaining_tool_executions=22,
        remaining_rejected_selections=3,
        remaining_user_interactions=3,
        remaining_draft_creations=1,
        remaining_status_lookups=3,
    )


class _FakeResponses:
    def __init__(self, output):
        self._output = output
        self.request = None

    async def create(self, **request):
        self.request = request
        return SimpleNamespace(output=self._output)


def _fake_client(*output):
    responses = _FakeResponses(output)
    return SimpleNamespace(responses=responses), responses


def _call(name: str, arguments: str):
    return SimpleNamespace(
        type="function_call",
        name=name,
        arguments=arguments,
    )


def test_deterministic_provider_is_explicit_and_selects_first_candidate() -> None:
    context = _context()
    provider = DeterministicSourceBackedDecisionProvider()

    selection = provider(context)

    first = context.candidate_snapshot.candidates[0]
    assert provider.mode == "deterministic_local"
    assert selection.candidate_id == first.candidate_id
    assert selection.reason_code == first.allowed_reason_codes[0]
    assert selection.observed_state_version == context.state_version


def test_model_provider_returns_current_selection_and_injects_version() -> None:
    context = _context()
    selected = context.candidate_snapshot.candidates[1]
    client, responses = _fake_client(
        _call(
            "select_source_backed_candidate",
            (
                '{"candidate_id":"'
                + selected.candidate_id
                + '","reason_code":"resolve_governance_block"}'
            ),
        )
    )
    provider = OpenAISourceBackedDecisionProvider(
        client=client,
        model="test-model",
        reasoning_effort="low",
    )

    selection = _run_immediate(provider(context))

    assert provider.mode == "model"
    assert selection.candidate_id == selected.candidate_id
    assert selection.reason_code == "resolve_governance_block"
    assert selection.observed_state_version == 7
    request = responses.request
    assert request["store"] is False
    assert request["parallel_tool_calls"] is False
    assert request["max_tool_calls"] == 1
    assert request["reasoning"] == {"effort": "low"}
    schema = request["tools"][0]["parameters"]
    assert set(schema["properties"]["candidate_id"]["enum"]) == {
        item.candidate_id
        for item in context.candidate_snapshot.candidates
    }


def test_model_provider_rejects_candidate_outside_current_snapshot() -> None:
    client, _ = _fake_client(
        _call(
            "select_source_backed_candidate",
            '{"candidate_id":"source-cand-cccccccccccccccccccccccc",'
            '"reason_code":"advance_unblocked_item"}',
        )
    )
    provider = OpenAISourceBackedDecisionProvider(
        client=client,
        model="test-model",
    )

    with pytest.raises(DecisionProviderError, match="快照之外"):
        _run_immediate(provider(_context()))


def test_model_provider_rejects_reason_not_allowed_for_selected_candidate() -> None:
    context = _context()
    selected = context.candidate_snapshot.candidates[0]
    client, _ = _fake_client(
        _call(
            "select_source_backed_candidate",
            (
                '{"candidate_id":"'
                + selected.candidate_id
                + '","reason_code":"resolve_governance_block"}'
            ),
        )
    )
    provider = OpenAISourceBackedDecisionProvider(
        client=client,
        model="test-model",
    )

    with pytest.raises(DecisionProviderError, match="理由不属于"):
        _run_immediate(provider(context))


def test_model_provider_requires_exactly_one_selection_call() -> None:
    client, _ = _fake_client()
    provider = OpenAISourceBackedDecisionProvider(
        client=client,
        model="test-model",
    )

    with pytest.raises(DecisionProviderError, match="唯一候选选择"):
        _run_immediate(provider(_context()))
