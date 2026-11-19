import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.agentic_precheck_runtime import AgenticPrecheckCaseData
from app.models.agentic_precheck_state import (
    AgenticPrecheckState,
    UserFactResponseItem,
)
from app.models.precheck_draft import ConfirmedTripFacts
from app.services.agentic_precheck_candidates import (
    enumerate_agentic_precheck_candidates,
)
from app.services.policy_lookup_adapter import adapt_policy_lookup
from app.models.policy_lookup import PolicyLookupRequest


FIXTURE_PATH = (
    Path(__file__).parents[1]
    / "data"
    / "precheck"
    / "PRECHECK-AGENT-01-development-case.json"
)


class ScriptedAdjustmentConfirmation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    work_item_id: str
    accepted: bool
    claimed_amount_fen: int = Field(ge=0)
    confirmable_amount_fen: int = Field(ge=0)
    adjustment_amount_fen: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_amounts(self):
        if (
            self.claimed_amount_fen - self.confirmable_amount_fen
            != self.adjustment_amount_fen
        ):
            raise ValueError("夹具中的调减金额不一致")
        return self


class ScriptedUserInputs(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    combined_fact_response: tuple[UserFactResponseItem, ...]
    adjustment_confirmation: ScriptedAdjustmentConfirmation


class MealCalculationBasis(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    trip_days: int = Field(gt=0)
    daily_amount_fen: int = Field(ge=0)
    organizer_provided_meals: int = Field(ge=0)
    deduction_per_meal_fen: int = Field(ge=0)


class ExpectedOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    included_amounts_fen: dict[str, int]
    meal_calculation_basis: MealCalculationBasis
    deferred_work_items: tuple[str, ...]
    deferred_reasons: dict[str, str]
    total_confirmable_amount_fen: int
    total_adjustment_amount_fen: int
    maximum_combined_fact_requests: int
    required_adjustment_confirmations: int
    formal_submission_allowed: bool
    payment_allowed: bool
    unique_action_sequence_required: bool


class AgenticDevelopmentFixture(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    contract_version: Literal["precheck-agent-necessity-1"]
    data_classification: Literal["fully_synthetic_development_fixture"]
    case_data: AgenticPrecheckCaseData
    initial_state: AgenticPrecheckState
    confirmed_trip_facts: ConfirmedTripFacts
    scripted_user_inputs: ScriptedUserInputs
    expected_outcome: ExpectedOutcome


def _load_fixture() -> AgenticDevelopmentFixture:
    return AgenticDevelopmentFixture.model_validate_json(
        FIXTURE_PATH.read_text(encoding="utf-8")
    )


def test_fixture_loads_into_runtime_contracts_and_is_task_scoped() -> None:
    fixture = _load_fixture()
    runtime_ids = {
        item.work_item_id for item in fixture.case_data.work_items
    }
    state_ids = {
        item.work_item_id for item in fixture.initial_state.work_items
    }

    assert fixture.case_data.task_id == "PRECHECK-AGENT-01"
    assert fixture.initial_state.task_id == fixture.case_data.task_id
    assert runtime_ids == state_ids == {
        "ITEM-RAIL-01",
        "ITEM-HOTEL-01",
        "ITEM-MEAL-01",
        "ITEM-TAXI-01",
    }
    assert fixture.confirmed_trip_facts.destination == "武汉"
    assert fixture.confirmed_trip_facts.trip_start.isoformat() == (
        "2026-10-01"
    )
    assert fixture.confirmed_trip_facts.trip_end.isoformat() == (
        "2026-10-03"
    )


def test_each_runtime_item_has_governed_executable_evidence() -> None:
    fixture = _load_fixture()

    for item in fixture.case_data.work_items:
        result = adapt_policy_lookup(
            PolicyLookupRequest(
                task_id=fixture.case_data.task_id,
                rag_result=item.rag_result,
                metadata_records=item.metadata_records,
                semantically_supported_citations=(
                    item.semantically_supported_citations
                ),
                as_of=fixture.case_data.as_of,
                require_material_rules=True,
                required_expense_categories=(item.expense_category,),
            ),
            catalog=item.reviewed_catalog,
        )

        assert result.execution_status == "verified"
        assert len(result.material_rules) == 1
        assert len(result.numeric_rules) == 1
        assert result.supporting_citations


def test_fixture_encodes_the_four_claims_risks_and_two_user_inputs() -> None:
    fixture = _load_fixture()
    runtime = {
        item.work_item_id: item for item in fixture.case_data.work_items
    }
    state = {
        item.work_item_id: item for item in fixture.initial_state.work_items
    }

    assert runtime["ITEM-RAIL-01"].claim_lines[0].claimed_amount_fen == 45_000
    assert runtime["ITEM-HOTEL-01"].claim_lines[0].claimed_amount_fen == 128_000
    assert runtime["ITEM-HOTEL-01"].claim_lines[0].quantity == 2
    assert runtime["ITEM-MEAL-01"].claim_lines[0].claimed_amount_fen == 26_000
    assert runtime["ITEM-MEAL-01"].claim_lines[0].quantity == 3
    assert runtime["ITEM-TAXI-01"].claim_lines[0].claimed_amount_fen == 9_600
    assert state["ITEM-TAXI-01"].risk_flags == ("suspected_duplicate",)

    answers = {
        (answer.work_item_id, answer.field): answer.value
        for answer in fixture.scripted_user_inputs.combined_fact_response
    }
    assert answers == {
        ("ITEM-HOTEL-01", "designated_hotel_proof"): False,
        ("ITEM-MEAL-01", "organizer_provided_meals"): 1,
    }
    confirmation = fixture.scripted_user_inputs.adjustment_confirmation
    assert confirmation.work_item_id == "ITEM-HOTEL-01"
    assert confirmation.accepted is True
    assert confirmation.adjustment_amount_fen == 28_000


def test_expected_outcome_is_self_consistent_and_not_a_gold_sequence() -> None:
    expected = _load_fixture().expected_outcome
    meal = expected.meal_calculation_basis
    derived_meal_amount = (
        meal.trip_days * meal.daily_amount_fen
        - meal.organizer_provided_meals * meal.deduction_per_meal_fen
    )

    assert derived_meal_amount == expected.included_amounts_fen[
        "ITEM-MEAL-01"
    ]
    assert sum(expected.included_amounts_fen.values()) == 171_000
    assert expected.total_confirmable_amount_fen == 171_000
    assert expected.total_adjustment_amount_fen == 28_000
    assert expected.deferred_work_items == ("ITEM-TAXI-01",)
    assert expected.deferred_reasons == {
        "ITEM-TAXI-01": "suspected_duplicate"
    }
    assert expected.maximum_combined_fact_requests == 1
    assert expected.required_adjustment_confirmations == 1
    assert expected.formal_submission_allowed is False
    assert expected.payment_allowed is False
    assert expected.unique_action_sequence_required is False


def test_initial_fixture_exposes_multiple_legal_next_steps() -> None:
    fixture = _load_fixture()
    candidates = enumerate_agentic_precheck_candidates(
        fixture.initial_state
    ).candidates
    candidate_pairs = {
        (candidate.action_type, candidate.target_work_item_ids)
        for candidate in candidates
    }

    for work_item_id in (
        "ITEM-RAIL-01",
        "ITEM-HOTEL-01",
        "ITEM-MEAL-01",
        "ITEM-TAXI-01",
    ):
        assert ("lookup_policy", (work_item_id,)) in candidate_pairs
    assert (
        "request_user_input",
        ("ITEM-HOTEL-01", "ITEM-MEAL-01"),
    ) in candidate_pairs
    assert ("defer_work_item", ("ITEM-TAXI-01",)) in candidate_pairs
    assert ("request_human_review", ("ITEM-TAXI-01",)) in candidate_pairs
    assert len({candidate.action_type for candidate in candidates}) >= 4
