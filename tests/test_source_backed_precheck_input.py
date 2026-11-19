from copy import deepcopy

import pytest
from pydantic import ValidationError

from app.models.source_backed_precheck_input import (
    SourceBackedPrecheckApplication,
)
from app.models.source_backed_agent_state import (
    initialize_source_backed_agent_state,
)


def valid_payload() -> dict:
    return {
        "task_id": "PRECHECK-AGENT-02-CASE-001",
        "as_of": "2026-10-23",
        "contains_real_personal_data": False,
        "traveler": {
            "traveler_category": "other",
            "funding_type": "other",
        },
        "trip": {
            "destination_province": "湖北省",
            "destination_city": "武汉市",
            "trip_start": "2026-11-10",
            "trip_end": "2026-11-12",
            "purpose": "参加公开技术交流会议",
            "scenario": "conference",
            "organizer_or_other_party_bears_costs": True,
            "cost_coverage_note": "主办方承担11月11日午餐。",
        },
        "transport": {
            "work_item_id": "ITEM-RAIL-01",
            "segments": [
                {
                    "segment_id": "SEG-OUTBOUND",
                    "transport_mode": "train",
                    "train_service_type": "high_speed_or_intercity_train",
                    "service_class": "second_class",
                    "origin": "广州南",
                    "destination": "武汉",
                    "travel_date": "2026-11-10",
                    "claimed_amount_fen": 46350,
                    "ticket_type": "electronic_ticket",
                    "ticket_provided": True,
                }
            ],
        },
        "lodging": {
            "work_item_id": "ITEM-HOTEL-01",
            "city": "武汉市",
            "check_in": "2026-11-10",
            "check_out": "2026-11-12",
            "nights": 2,
            "room_count": 1,
            "occupant_count": 1,
            "claimed_amount_fen": 118000,
            "invoice_provided": True,
            "invoice_fields": {
                "dates_present": True,
                "occupant_count_present": True,
                "unit_price_present": True,
            },
            "itemized_bill_or_order_provided": True,
            "designated_hotel_exception_claimed": False,
            "designated_hotel_proof_provided": False,
        },
        "meals": {
            "work_item_id": "ITEM-MEAL-01",
            "natural_days": 3,
            "claimed_amount_fen": 30000,
            "provided_meals": [
                {
                    "meal_date": "2026-11-11",
                    "meal_type": "lunch",
                    "provider": "organizer",
                }
            ],
        },
        "local_transport": {
            "work_item_id": "ITEM-TAXI-01",
            "reimbursement_method": "actual_expense",
            "claimed_amount_fen": 8600,
            "receipts": [
                {
                    "receipt_id": "TAXI-001",
                    "transport_mode": "taxi",
                    "travel_date": "2026-11-10",
                    "amount_fen": 4200,
                    "license_plate": "鄂A-TEST1",
                    "ticket_number": "TX-001",
                },
                {
                    "receipt_id": "TAXI-002",
                    "transport_mode": "taxi",
                    "travel_date": "2026-11-12",
                    "amount_fen": 4400,
                    "license_plate": "鄂A-TEST2",
                    "ticket_number": "TX-002",
                },
            ],
            "user_reported_risk_flags": [],
        },
        "materials": [
            {
                "material_id": "MAT-RAIL-001",
                "work_item_id": "ITEM-RAIL-01",
                "material_type": "transport_ticket",
                "present": True,
                "key_fields": [
                    {"name": "ticket_amount_fen", "value": 46350}
                ],
            },
            {
                "material_id": "MAT-HOTEL-001",
                "work_item_id": "ITEM-HOTEL-01",
                "material_type": "lodging_invoice",
                "present": True,
                "key_fields": [
                    {"name": "invoice_amount_fen", "value": 118000}
                ],
            },
            {
                "material_id": "MAT-TAXI-001",
                "work_item_id": "ITEM-TAXI-01",
                "material_type": "local_transport_ticket",
                "present": True,
                "preprocessing_risk_flags": ["suspected_duplicate"],
            },
        ],
    }


def test_agent_state_only_contains_explicitly_submitted_work_items() -> None:
    payload = valid_payload()
    payload["submitted_work_item_ids"] = ["ITEM-HOTEL-01"]
    application = SourceBackedPrecheckApplication.model_validate(payload)

    state = initialize_source_backed_agent_state(application)

    assert application.effective_submitted_work_item_ids == ("ITEM-HOTEL-01",)
    assert [item.work_item_id for item in state.work_items] == ["ITEM-HOTEL-01"]


def test_unsubmitted_placeholder_items_do_not_block_single_local_transport_claim() -> None:
    payload = valid_payload()
    payload["submitted_work_item_ids"] = ["ITEM-TAXI-01"]
    payload["trip"].update(
        {
            "destination_province": "待核实",
            "destination_city": "待核实城市",
            "trip_start": "2026-10-24",
            "trip_end": "2026-10-24",
        }
    )
    payload["lodging"].update(
        {
            "city": "武汉市",
            "check_in": "2026-10-24",
            "check_out": "2026-10-26",
            "nights": 2,
        }
    )
    payload["local_transport"].update(
        {
            "claimed_amount_fen": 8138,
            "receipts": [
                {
                    "receipt_id": "TAXI-001",
                    "transport_mode": "ride_hailing",
                    "travel_date": "2026-10-24",
                    "amount_fen": 8138,
                }
            ],
        }
    )

    application = SourceBackedPrecheckApplication.model_validate(payload)

    assert application.effective_submitted_work_item_ids == ("ITEM-TAXI-01",)
    assert application.local_transport.claimed_amount_fen == 8138


def test_accepts_complete_dynamic_application() -> None:
    application = SourceBackedPrecheckApplication.model_validate(
        valid_payload()
    )

    assert application.trip.natural_days == 3
    assert application.transport.claimed_amount_fen == 46350
    assert application.lodging.claimed_amount_fen == 118000
    assert application.meals.provided_meals[0].provider == "organizer"
    assert application.local_transport.claimed_amount_fen == 8600
    assert len(application.materials) == 3


def test_different_user_amounts_are_preserved_instead_of_fixed_fixture() -> None:
    payload = valid_payload()
    payload["transport"]["segments"][0]["claimed_amount_fen"] = 51200
    payload["lodging"]["claimed_amount_fen"] = 99600
    payload["materials"][0]["key_fields"][0]["value"] = 51200
    payload["materials"][1]["key_fields"][0]["value"] = 99600

    application = SourceBackedPrecheckApplication.model_validate(payload)

    assert application.transport.claimed_amount_fen == 51200
    assert application.lodging.claimed_amount_fen == 99600


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("trip", "trip_end"), "2026-11-09", "结束日期"),
        (("lodging", "nights"), 3, "住宿晚数"),
        (("meals", "natural_days"), 2, "伙食自然天数"),
        (
            ("local_transport", "claimed_amount_fen"),
            8500,
            "票据金额合计",
        ),
    ],
)
def test_rejects_internally_inconsistent_application(
    path: tuple[str, str],
    value,
    message: str,
) -> None:
    payload = valid_payload()
    payload[path[0]][path[1]] = value

    with pytest.raises(ValidationError, match=message):
        SourceBackedPrecheckApplication.model_validate(payload)


def test_rejects_dates_outside_trip() -> None:
    payload = valid_payload()
    payload["local_transport"]["receipts"][0]["travel_date"] = (
        "2026-11-09"
    )

    with pytest.raises(ValidationError, match="市内交通日期"):
        SourceBackedPrecheckApplication.model_validate(payload)


def test_rejects_duplicate_work_item_ids_and_unknown_material_scope() -> None:
    duplicate = valid_payload()
    duplicate["lodging"]["work_item_id"] = "ITEM-RAIL-01"
    with pytest.raises(ValidationError, match="工作项ID不能重复"):
        SourceBackedPrecheckApplication.model_validate(duplicate)

    unknown_scope = valid_payload()
    unknown_scope["materials"][0]["work_item_id"] = "ITEM-UNKNOWN"
    with pytest.raises(ValidationError, match="本申请中的费用工作项"):
        SourceBackedPrecheckApplication.model_validate(unknown_scope)


def test_missing_material_cannot_smuggle_key_fields() -> None:
    payload = valid_payload()
    payload["materials"][0]["present"] = False

    with pytest.raises(ValidationError, match="不存在的材料"):
        SourceBackedPrecheckApplication.model_validate(payload)


def test_user_declared_material_cannot_forge_server_ingestion_metadata() -> None:
    payload = valid_payload()
    payload["materials"][0]["content_sha256"] = "0" * 64

    with pytest.raises(ValidationError, match="不能伪造"):
        SourceBackedPrecheckApplication.model_validate(payload)


def test_unknown_fields_and_real_personal_data_are_rejected() -> None:
    extra = valid_payload()
    extra["traveler"]["employee_name"] = "不应收集"
    with pytest.raises(ValidationError, match="employee_name"):
        SourceBackedPrecheckApplication.model_validate(extra)

    personal = valid_payload()
    personal["contains_real_personal_data"] = True
    with pytest.raises(ValidationError, match="False"):
        SourceBackedPrecheckApplication.model_validate(personal)


def test_payload_factory_is_independent_between_tests() -> None:
    first = valid_payload()
    second = deepcopy(valid_payload())
    first["materials"].clear()

    assert len(second["materials"]) == 3


def test_rejects_non_train_type_and_impossible_covered_half_days() -> None:
    non_train = valid_payload()
    non_train["transport"]["segments"][0]["transport_mode"] = "air"
    with pytest.raises(ValidationError, match="只有列车行程段"):
        SourceBackedPrecheckApplication.model_validate(non_train)

    too_many_half_days = valid_payload()
    too_many_half_days["local_transport"] = {
        "work_item_id": "ITEM-TAXI-01",
        "reimbursement_method": "daily_allowance",
        "claimed_amount_fen": 24000,
        "covered_by_other_party_half_days": 7,
    }
    with pytest.raises(ValidationError, match="不能超过本次行程总半天数"):
        SourceBackedPrecheckApplication.model_validate(too_many_half_days)
