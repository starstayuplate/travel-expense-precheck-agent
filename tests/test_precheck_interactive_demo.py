from fastapi.testclient import TestClient

from app.main import app
from app.models.precheck_interactive_demo import (
    PrecheckInteractiveAdjustmentAnswer,
    PrecheckInteractiveFactAnswer,
)
from app.services.precheck_interactive_demo import (
    PrecheckDemoSessionConflict,
    InMemoryPrecheckInteractiveDemoService,
    get_precheck_interactive_demo_service,
)


def _facts(snapshot, *, hotel_proof: bool = False, meals: int = 1):
    request = snapshot.pending_fact_request
    assert request is not None
    return PrecheckInteractiveFactAnswer(
        request_id=request.request_id,
        designated_hotel_proof=hotel_proof,
        organizer_provided_meals=meals,
    )


def test_interactive_service_pauses_for_real_user_facts() -> None:
    service = InMemoryPrecheckInteractiveDemoService()

    snapshot = service.start()

    assert snapshot.phase == "awaiting_facts"
    assert snapshot.interactions_completed == 0
    assert len(snapshot.decisions) == 9
    assert snapshot.pending_fact_request is not None
    assert {
        item.field for item in snapshot.pending_fact_request.items
    } == {
        "designated_hotel_proof",
        "organizer_provided_meals",
    }
    assert snapshot.pending_adjustment_confirmation is None
    assert snapshot.draft_id is None
    assert snapshot.formal_submission_performed is False
    assert snapshot.payment_performed is False


def test_interactive_service_uses_answers_then_pauses_for_adjustment() -> None:
    service = InMemoryPrecheckInteractiveDemoService()
    started = service.start()

    snapshot = service.submit_facts(
        started.session_id,
        _facts(started, hotel_proof=False, meals=1),
    )

    assert snapshot.phase == "awaiting_adjustment"
    assert snapshot.interactions_completed == 1
    assert len(snapshot.decisions) == 11
    assert snapshot.pending_fact_request is None
    adjustment = snapshot.pending_adjustment_confirmation
    assert adjustment is not None
    assert adjustment.claimed_amount_fen == 128_000
    assert adjustment.confirmable_amount_fen == 100_000
    assert adjustment.adjustment_amount_fen == 28_000
    resolved = {
        (item.work_item_id, fact.field): fact.value
        for item in snapshot.work_items
        for fact in item.resolved_facts
    }
    assert resolved == {
        ("ITEM-HOTEL-01", "designated_hotel_proof"): False,
        ("ITEM-MEAL-01", "organizer_provided_meals"): 1,
    }


def test_accepting_adjustment_completes_the_expected_draft() -> None:
    service = InMemoryPrecheckInteractiveDemoService()
    started = service.start()
    waiting = service.submit_facts(
        started.session_id,
        _facts(started),
    )
    request = waiting.pending_adjustment_confirmation
    assert request is not None

    completed = service.submit_adjustment(
        started.session_id,
        PrecheckInteractiveAdjustmentAnswer(
            request_id=request.request_id,
            accepted=True,
        ),
    )

    assert completed.phase == "completed"
    assert completed.interactions_completed == 2
    assert len(completed.decisions) == 12
    assert completed.draft_id is not None
    assert completed.included_work_item_ids == (
        "ITEM-HOTEL-01",
        "ITEM-MEAL-01",
        "ITEM-RAIL-01",
    )
    assert completed.deferred_work_item_ids == ("ITEM-TAXI-01",)
    assert completed.total_confirmable_amount_fen == 171_000
    assert completed.total_adjustment_amount_fen == 28_000


def test_declining_adjustment_changes_the_actual_draft() -> None:
    service = InMemoryPrecheckInteractiveDemoService()
    started = service.start()
    waiting = service.submit_facts(
        started.session_id,
        _facts(started),
    )
    request = waiting.pending_adjustment_confirmation
    assert request is not None

    completed = service.submit_adjustment(
        started.session_id,
        PrecheckInteractiveAdjustmentAnswer(
            request_id=request.request_id,
            accepted=False,
        ),
    )

    assert completed.phase == "completed"
    assert completed.included_work_item_ids == (
        "ITEM-MEAL-01",
        "ITEM-RAIL-01",
    )
    assert completed.deferred_work_item_ids == (
        "ITEM-HOTEL-01",
        "ITEM-TAXI-01",
    )
    assert completed.total_confirmable_amount_fen == 71_000
    assert completed.total_adjustment_amount_fen == 0


def test_stale_fact_answer_cannot_be_submitted_twice() -> None:
    service = InMemoryPrecheckInteractiveDemoService()
    started = service.start()
    answer = _facts(started)
    service.submit_facts(started.session_id, answer)

    try:
        service.submit_facts(started.session_id, answer)
    except PrecheckDemoSessionConflict as error:
        assert "不在等待事实补充阶段" in str(error)
    else:
        raise AssertionError("同一事实回答不能重复提交")


def test_interactive_api_runs_all_three_stages() -> None:
    service = InMemoryPrecheckInteractiveDemoService()
    app.dependency_overrides[get_precheck_interactive_demo_service] = (
        lambda: service
    )
    try:
        with TestClient(app) as client:
            started_response = client.post(
                "/api/precheck/rag-agent-demo/sessions"
            )
            assert started_response.status_code == 201
            started = started_response.json()

            facts_response = client.post(
                "/api/precheck/rag-agent-demo/sessions/"
                f"{started['session_id']}/facts",
                json={
                    "request_id": started[
                        "pending_fact_request"
                    ]["request_id"],
                    "designated_hotel_proof": False,
                    "organizer_provided_meals": 1,
                },
            )
            assert facts_response.status_code == 200
            waiting = facts_response.json()

            adjustment_response = client.post(
                "/api/precheck/rag-agent-demo/sessions/"
                f"{started['session_id']}/adjustment",
                json={
                    "request_id": waiting[
                        "pending_adjustment_confirmation"
                    ]["request_id"],
                    "accepted": True,
                },
            )
    finally:
        app.dependency_overrides.clear()

    assert waiting["phase"] == "awaiting_adjustment"
    assert adjustment_response.status_code == 200
    completed = adjustment_response.json()
    assert completed["phase"] == "completed"
    assert completed["total_confirmable_amount_fen"] == 171_000
    assert completed["formal_submission_performed"] is False
    assert completed["payment_performed"] is False


def test_interactive_api_reports_unknown_session_and_strict_input() -> None:
    service = InMemoryPrecheckInteractiveDemoService()
    app.dependency_overrides[get_precheck_interactive_demo_service] = (
        lambda: service
    )
    try:
        with TestClient(app) as client:
            missing = client.post(
                "/api/precheck/rag-agent-demo/sessions/missing/facts",
                json={
                    "request_id": "fact-request-missing",
                    "designated_hotel_proof": False,
                    "organizer_provided_meals": 1,
                },
            )
            invalid = client.post(
                "/api/precheck/rag-agent-demo/sessions/missing/facts",
                json={
                    "request_id": "fact-request-missing",
                    "designated_hotel_proof": "false",
                    "organizer_provided_meals": 1,
                },
            )
    finally:
        app.dependency_overrides.clear()

    assert missing.status_code == 404
    assert invalid.status_code == 422
