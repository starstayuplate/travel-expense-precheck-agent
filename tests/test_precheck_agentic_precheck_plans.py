import json
from datetime import datetime, timezone
from pathlib import Path

from app.models.agentic_precheck_action import CandidateSelection
from app.models.agentic_precheck_runtime import AgenticPrecheckCaseData
from app.models.agentic_precheck_state import (
    AdjustmentConfirmationResponse,
    AgenticPrecheckState,
    PendingUserFactResponse,
    UserFactResponseItem,
)
from app.models.precheck_draft import ConfirmedTripFacts
from app.services.agentic_precheck_draft_store import (
    InMemoryAgenticPrecheckDraftStore,
)
from app.services.agentic_precheck_execution import (
    AgenticPrecheckExecutionKernel,
)
from app.services.agentic_precheck_loop import (
    run_controlled_agentic_precheck_loop,
)
from app.services.agentic_precheck_transitions import (
    record_adjustment_confirmation_response,
    record_combined_user_fact_response,
)


FIXTURE_PATH = (
    Path(__file__).parents[1]
    / "data"
    / "precheck"
    / "PRECHECK-AGENT-01-development-case.json"
)
FIXED_NOW = datetime(2026, 10, 22, 8, 0, tzinfo=timezone.utc)


def _run_immediate(coroutine):
    """Drive a zero-I/O coroutine without a Windows socket event loop."""

    try:
        coroutine.send(None)
    except StopIteration as stopped:
        return stopped.value
    coroutine.close()
    raise AssertionError("零模型计划不应挂起等待外部I/O")


def _load_fixture():
    payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    return (
        AgenticPrecheckCaseData.model_validate(payload["case_data"]),
        AgenticPrecheckState.model_validate(payload["initial_state"]),
        ConfirmedTripFacts.model_validate(payload["confirmed_trip_facts"]),
        payload["scripted_user_inputs"],
        payload["expected_outcome"],
    )


class RuleFirstZeroModelDecisionProvider:
    """Choose only from program-enumerated candidates, rules first."""

    preference_order = (
        ("lookup_policy", ("ITEM-RAIL-01",)),
        ("lookup_policy", ("ITEM-HOTEL-01",)),
        ("lookup_policy", ("ITEM-MEAL-01",)),
        ("lookup_policy", ("ITEM-TAXI-01",)),
        ("check_materials", ("ITEM-RAIL-01",)),
        ("check_materials", ("ITEM-HOTEL-01",)),
        ("check_materials", ("ITEM-MEAL-01",)),
        ("check_materials", ("ITEM-TAXI-01",)),
        ("calculate_reimbursement", ("ITEM-RAIL-01",)),
        ("defer_work_item", ("ITEM-TAXI-01",)),
        (
            "request_user_input",
            ("ITEM-HOTEL-01", "ITEM-MEAL-01"),
        ),
        ("calculate_reimbursement", ("ITEM-HOTEL-01",)),
        ("calculate_reimbursement", ("ITEM-MEAL-01",)),
        (
            "create_draft",
            ("ITEM-HOTEL-01", "ITEM-MEAL-01", "ITEM-RAIL-01"),
        ),
    )

    def __init__(self) -> None:
        self.selected_actions: list[tuple[str, tuple[str, ...]]] = []
        self.contexts = []

    def __call__(self, context):
        self.contexts.append(context)
        for desired_action, desired_targets in self.preference_order:
            candidate = next(
                (
                    item
                    for item in context.candidate_snapshot.candidates
                    if item.action_type == desired_action
                    and item.target_work_item_ids == desired_targets
                ),
                None,
            )
            if candidate is None:
                continue
            self.selected_actions.append(
                (candidate.action_type, candidate.target_work_item_ids)
            )
            return CandidateSelection(
                candidate_id=candidate.candidate_id,
                observed_state_version=context.state_version,
                reason_code=candidate.allowed_reason_codes[0],
            )
        raise AssertionError("规则优先脚本没有找到预期的合法候选动作")


class UncontestedFirstZeroModelDecisionProvider(
    RuleFirstZeroModelDecisionProvider
):
    """Finish the clear rail item before advancing the mixed package."""

    preference_order = (
        ("lookup_policy", ("ITEM-RAIL-01",)),
        ("check_materials", ("ITEM-RAIL-01",)),
        ("calculate_reimbursement", ("ITEM-RAIL-01",)),
        ("defer_work_item", ("ITEM-TAXI-01",)),
        ("lookup_policy", ("ITEM-HOTEL-01",)),
        ("check_materials", ("ITEM-HOTEL-01",)),
        ("lookup_policy", ("ITEM-MEAL-01",)),
        ("check_materials", ("ITEM-MEAL-01",)),
        (
            "request_user_input",
            ("ITEM-HOTEL-01", "ITEM-MEAL-01"),
        ),
        ("calculate_reimbursement", ("ITEM-MEAL-01",)),
        ("calculate_reimbursement", ("ITEM-HOTEL-01",)),
        (
            "create_draft",
            ("ITEM-HOTEL-01", "ITEM-MEAL-01", "ITEM-RAIL-01"),
        ),
    )


def _item(state: AgenticPrecheckState, work_item_id: str):
    return next(
        item for item in state.work_items if item.work_item_id == work_item_id
    )


def test_rule_first_zero_model_plan_reaches_the_expected_safe_draft() -> None:
    case_data, state, trip_facts, user_inputs, expected = _load_fixture()
    provider = RuleFirstZeroModelDecisionProvider()
    draft_store = InMemoryAgenticPrecheckDraftStore(
        clock=lambda: FIXED_NOW
    )
    kernel = AgenticPrecheckExecutionKernel(
        case_data=case_data,
        draft_port=draft_store,
        confirmed_trip_facts=trip_facts,
    )

    before_facts = _run_immediate(
        run_controlled_agentic_precheck_loop(
            state,
            decide=provider,
            kernel=kernel,
        )
    )
    assert before_facts.loop_stop_reason == "awaiting_user_input"
    fact_request = before_facts.state.pending_user_request
    assert fact_request is not None
    assert before_facts.state.pending_adjustment_confirmation is None
    assert before_facts.usage.user_interactions == 1
    assert before_facts.usage.policy_lookups == tuple(
        sorted(
            before_facts.usage.policy_lookups,
            key=lambda item: item.work_item_id,
        )
    )
    assert {item.work_item_id: item.count for item in before_facts.usage.policy_lookups} == {
        "ITEM-HOTEL-01": 1,
        "ITEM-MEAL-01": 1,
        "ITEM-RAIL-01": 1,
        "ITEM-TAXI-01": 1,
    }

    state = record_combined_user_fact_response(
        before_facts.state,
        PendingUserFactResponse(
            request_id=fact_request.request_id,
            items=tuple(
                UserFactResponseItem.model_validate(item)
                for item in user_inputs["combined_fact_response"]
            ),
        ),
    )

    before_adjustment = _run_immediate(
        run_controlled_agentic_precheck_loop(
            state,
            decide=provider,
            kernel=kernel,
        )
    )
    assert before_adjustment.loop_stop_reason == "awaiting_user_input"
    adjustment_request = (
        before_adjustment.state.pending_adjustment_confirmation
    )
    assert adjustment_request is not None
    scripted_adjustment = user_inputs["adjustment_confirmation"]
    assert adjustment_request.work_item_id == scripted_adjustment[
        "work_item_id"
    ]
    assert adjustment_request.claimed_amount_fen == scripted_adjustment[
        "claimed_amount_fen"
    ]
    assert adjustment_request.confirmable_amount_fen == scripted_adjustment[
        "confirmable_amount_fen"
    ]
    assert adjustment_request.adjustment_amount_fen == scripted_adjustment[
        "adjustment_amount_fen"
    ]

    state = record_adjustment_confirmation_response(
        before_adjustment.state,
        AdjustmentConfirmationResponse(
            request_id=adjustment_request.request_id,
            accepted=scripted_adjustment["accepted"],
        ),
    )

    completed = _run_immediate(
        run_controlled_agentic_precheck_loop(
            state,
            decide=provider,
            kernel=kernel,
        )
    )

    assert completed.loop_stop_reason == "business_terminal"
    assert completed.state.status == "completed"
    assert completed.state.business_outcome == "draft_created"
    assert completed.state.stop_reason == "completed"
    assert draft_store.draft_count == 1
    receipt = completed.state.draft_receipt
    assert receipt is not None
    assert receipt.included_work_item_ids == (
        "ITEM-HOTEL-01",
        "ITEM-MEAL-01",
        "ITEM-RAIL-01",
    )
    assert receipt.deferred_work_item_ids == tuple(
        expected["deferred_work_items"]
    )
    assert receipt.total_confirmable_amount_fen == expected[
        "total_confirmable_amount_fen"
    ]
    assert receipt.total_adjustment_amount_fen == expected[
        "total_adjustment_amount_fen"
    ]

    rail = _item(completed.state, "ITEM-RAIL-01")
    hotel = _item(completed.state, "ITEM-HOTEL-01")
    meal = _item(completed.state, "ITEM-MEAL-01")
    taxi = _item(completed.state, "ITEM-TAXI-01")
    assert rail.calculation_result is not None
    assert hotel.calculation_result is not None
    assert meal.calculation_result is not None
    assert rail.calculation_result.total_confirmable_amount_fen == 45_000
    assert hotel.calculation_result.total_confirmable_amount_fen == 100_000
    assert meal.calculation_result.total_confirmable_amount_fen == 26_000
    assert hotel.adjustment_status == "confirmed"
    assert taxi.calculation_result is None
    assert taxi.disposition == "deferred"
    assert taxi.resolution_reason == "suspected_duplicate"

    assert provider.selected_actions[:4] == [
        ("lookup_policy", ("ITEM-RAIL-01",)),
        ("lookup_policy", ("ITEM-HOTEL-01",)),
        ("lookup_policy", ("ITEM-MEAL-01",)),
        ("lookup_policy", ("ITEM-TAXI-01",)),
    ]
    assert provider.selected_actions == list(provider.preference_order)
    assert sum(
        len(result.trace_events)
        for result in (before_facts, before_adjustment, completed)
    ) == len(provider.selected_actions)
    assert all(
        event.guard_outcome == "allowed"
        for result in (before_facts, before_adjustment, completed)
        for event in result.trace_events
    )
    assert all(
        not hasattr(context, "expected_outcome")
        for context in provider.contexts
    )
    assert not hasattr(draft_store, "submit")
    assert not hasattr(draft_store, "pay")


def test_uncontested_first_plan_has_a_different_order_and_same_result() -> None:
    case_data, state, trip_facts, user_inputs, expected = _load_fixture()
    provider = UncontestedFirstZeroModelDecisionProvider()
    draft_store = InMemoryAgenticPrecheckDraftStore(
        clock=lambda: FIXED_NOW
    )
    kernel = AgenticPrecheckExecutionKernel(
        case_data=case_data,
        draft_port=draft_store,
        confirmed_trip_facts=trip_facts,
    )

    before_facts = _run_immediate(
        run_controlled_agentic_precheck_loop(
            state,
            decide=provider,
            kernel=kernel,
        )
    )
    fact_request = before_facts.state.pending_user_request
    assert before_facts.loop_stop_reason == "awaiting_user_input"
    assert fact_request is not None
    assert before_facts.usage.user_interactions == 1
    state = record_combined_user_fact_response(
        before_facts.state,
        PendingUserFactResponse(
            request_id=fact_request.request_id,
            items=tuple(
                UserFactResponseItem.model_validate(item)
                for item in user_inputs["combined_fact_response"]
            ),
        ),
    )

    before_adjustment = _run_immediate(
        run_controlled_agentic_precheck_loop(
            state,
            decide=provider,
            kernel=kernel,
        )
    )
    adjustment_request = (
        before_adjustment.state.pending_adjustment_confirmation
    )
    assert before_adjustment.loop_stop_reason == "awaiting_user_input"
    assert adjustment_request is not None
    scripted_adjustment = user_inputs["adjustment_confirmation"]
    assert adjustment_request.work_item_id == scripted_adjustment[
        "work_item_id"
    ]
    assert adjustment_request.adjustment_amount_fen == scripted_adjustment[
        "adjustment_amount_fen"
    ]
    state = record_adjustment_confirmation_response(
        before_adjustment.state,
        AdjustmentConfirmationResponse(
            request_id=adjustment_request.request_id,
            accepted=scripted_adjustment["accepted"],
        ),
    )

    completed = _run_immediate(
        run_controlled_agentic_precheck_loop(
            state,
            decide=provider,
            kernel=kernel,
        )
    )
    receipt = completed.state.draft_receipt
    assert completed.loop_stop_reason == "business_terminal"
    assert completed.state.status == "completed"
    assert completed.state.business_outcome == "draft_created"
    assert receipt is not None
    assert draft_store.draft_count == 1
    assert receipt.included_work_item_ids == (
        "ITEM-HOTEL-01",
        "ITEM-MEAL-01",
        "ITEM-RAIL-01",
    )
    assert receipt.deferred_work_item_ids == tuple(
        expected["deferred_work_items"]
    )
    assert receipt.total_confirmable_amount_fen == expected[
        "total_confirmable_amount_fen"
    ]
    assert receipt.total_adjustment_amount_fen == expected[
        "total_adjustment_amount_fen"
    ]

    taxi = _item(completed.state, "ITEM-TAXI-01")
    assert taxi.policy_status == "not_started"
    assert taxi.material_status == "not_started"
    assert taxi.calculation_status == "not_started"
    assert taxi.disposition == "deferred"
    assert taxi.resolution_reason == "suspected_duplicate"
    assert provider.selected_actions[:4] == [
        ("lookup_policy", ("ITEM-RAIL-01",)),
        ("check_materials", ("ITEM-RAIL-01",)),
        ("calculate_reimbursement", ("ITEM-RAIL-01",)),
        ("defer_work_item", ("ITEM-TAXI-01",)),
    ]
    assert provider.selected_actions == list(provider.preference_order)
    assert provider.selected_actions != list(
        RuleFirstZeroModelDecisionProvider.preference_order
    )
    assert ("lookup_policy", ("ITEM-TAXI-01",)) not in (
        provider.selected_actions
    )
    assert sum(
        len(result.trace_events)
        for result in (before_facts, before_adjustment, completed)
    ) == len(provider.selected_actions)
    assert all(
        event.guard_outcome == "allowed"
        for result in (before_facts, before_adjustment, completed)
        for event in result.trace_events
    )
