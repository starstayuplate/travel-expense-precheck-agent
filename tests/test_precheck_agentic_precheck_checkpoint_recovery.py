from pathlib import Path

from app.models.agentic_precheck_state import (
    AdjustmentConfirmationResponse,
    PendingUserFactResponse,
    UserFactResponseItem,
)
from app.services.agentic_precheck_checkpoint_store import (
    JsonAgenticPrecheckCheckpointStore,
)
from app.services.agentic_precheck_draft_store import (
    InMemoryAgenticPrecheckDraftStore,
)
from app.services.agentic_precheck_execution import (
    AgenticPrecheckExecutionKernel,
)
from app.services.agentic_precheck_loop import (
    run_controlled_agentic_precheck_loop,
)
from tests.test_precheck_agentic_precheck_plans import (
    FIXED_NOW,
    RuleFirstZeroModelDecisionProvider,
    _item,
    _load_fixture,
    _run_immediate,
)


SESSION_ID = "session-agentic-restart"


def test_restart_after_combined_question_does_not_repeat_successful_steps(
    tmp_path: Path,
) -> None:
    case_data, initial, trip_facts, user_inputs, expected = _load_fixture()
    draft_store = InMemoryAgenticPrecheckDraftStore(
        clock=lambda: FIXED_NOW
    )
    first_checkpoint_store = JsonAgenticPrecheckCheckpointStore(
        tmp_path,
        clock=lambda: FIXED_NOW,
    )
    first_provider = RuleFirstZeroModelDecisionProvider()
    first_kernel = AgenticPrecheckExecutionKernel(
        case_data=case_data,
        draft_port=draft_store,
        confirmed_trip_facts=trip_facts,
        checkpoint_store=first_checkpoint_store,
        session_id=SESSION_ID,
    )

    before_restart = _run_immediate(
        run_controlled_agentic_precheck_loop(
            initial,
            decide=first_provider,
            kernel=first_kernel,
        )
    )
    assert before_restart.loop_stop_reason == "awaiting_user_input"
    assert before_restart.state.pending_user_request is not None
    saved_before_restart = first_checkpoint_store.load(
        session_id=SESSION_ID,
        task_id=case_data.task_id,
    )
    assert saved_before_restart is not None
    assert saved_before_restart.state == before_restart.state
    rail_before = _item(before_restart.state, "ITEM-RAIL-01")
    hotel_before = _item(before_restart.state, "ITEM-HOTEL-01")
    meal_before = _item(before_restart.state, "ITEM-MEAL-01")
    taxi_before = _item(before_restart.state, "ITEM-TAXI-01")
    assert rail_before.calculation_status == "completed"
    assert hotel_before.material_status == "complete"
    assert meal_before.material_status == "complete"
    assert taxi_before.disposition == "deferred"

    restarted_checkpoint_store = JsonAgenticPrecheckCheckpointStore(
        tmp_path,
        clock=lambda: FIXED_NOW,
    )
    loaded = restarted_checkpoint_store.load(
        session_id=SESSION_ID,
        task_id=case_data.task_id,
    )
    assert loaded is not None
    assert loaded.state == before_restart.state
    restarted_kernel = AgenticPrecheckExecutionKernel(
        case_data=case_data,
        draft_port=draft_store,
        confirmed_trip_facts=trip_facts,
        checkpoint_store=restarted_checkpoint_store,
        session_id=SESSION_ID,
    )
    restarted_provider = RuleFirstZeroModelDecisionProvider()
    fact_request = loaded.state.pending_user_request
    assert fact_request is not None
    answered_facts = restarted_kernel.apply_combined_user_fact_response(
        loaded.state,
        PendingUserFactResponse(
            request_id=fact_request.request_id,
            items=tuple(
                UserFactResponseItem.model_validate(item)
                for item in user_inputs["combined_fact_response"]
            ),
        ),
    )
    assert answered_facts.checkpoint_saved is True

    before_adjustment = _run_immediate(
        run_controlled_agentic_precheck_loop(
            answered_facts.state,
            decide=restarted_provider,
            kernel=restarted_kernel,
        )
    )
    adjustment_request = (
        before_adjustment.state.pending_adjustment_confirmation
    )
    assert before_adjustment.loop_stop_reason == "awaiting_user_input"
    assert adjustment_request is not None
    answered_adjustment = (
        restarted_kernel.apply_adjustment_confirmation_response(
            before_adjustment.state,
            AdjustmentConfirmationResponse(
                request_id=adjustment_request.request_id,
                accepted=user_inputs["adjustment_confirmation"][
                    "accepted"
                ],
            ),
        )
    )
    assert answered_adjustment.checkpoint_saved is True

    completed = _run_immediate(
        run_controlled_agentic_precheck_loop(
            answered_adjustment.state,
            decide=restarted_provider,
            kernel=restarted_kernel,
        )
    )
    assert completed.loop_stop_reason == "business_terminal"
    assert completed.state.status == "completed"
    assert completed.state.business_outcome == "draft_created"
    assert draft_store.draft_count == 1
    receipt = completed.state.draft_receipt
    assert receipt is not None
    assert receipt.total_confirmable_amount_fen == expected[
        "total_confirmable_amount_fen"
    ]
    assert receipt.total_adjustment_amount_fen == expected[
        "total_adjustment_amount_fen"
    ]

    assert restarted_provider.selected_actions == [
        ("calculate_reimbursement", ("ITEM-HOTEL-01",)),
        ("calculate_reimbursement", ("ITEM-MEAL-01",)),
        (
            "create_draft",
            ("ITEM-HOTEL-01", "ITEM-MEAL-01", "ITEM-RAIL-01"),
        ),
    ]
    forbidden_repeats = {
        "lookup_policy",
        "check_materials",
        "defer_work_item",
        "request_user_input",
    }
    assert not any(
        action_type in forbidden_repeats
        for action_type, _ in restarted_provider.selected_actions
    )
    assert (
        "calculate_reimbursement",
        ("ITEM-RAIL-01",),
    ) not in restarted_provider.selected_actions

    final_rail = _item(completed.state, "ITEM-RAIL-01")
    final_hotel = _item(completed.state, "ITEM-HOTEL-01")
    final_meal = _item(completed.state, "ITEM-MEAL-01")
    final_taxi = _item(completed.state, "ITEM-TAXI-01")
    assert final_rail.policy_result == rail_before.policy_result
    assert final_rail.material_result == rail_before.material_result
    assert final_rail.calculation_result == rail_before.calculation_result
    assert final_hotel.policy_result == hotel_before.policy_result
    assert final_hotel.material_result == hotel_before.material_result
    assert final_meal.policy_result == meal_before.policy_result
    assert final_meal.material_result == meal_before.material_result
    assert final_taxi == taxi_before

    final_process_store = JsonAgenticPrecheckCheckpointStore(
        tmp_path,
        clock=lambda: FIXED_NOW,
    )
    final_checkpoint = final_process_store.load(
        session_id=SESSION_ID,
        task_id=case_data.task_id,
    )
    assert final_checkpoint is not None
    assert final_checkpoint.state == completed.state
