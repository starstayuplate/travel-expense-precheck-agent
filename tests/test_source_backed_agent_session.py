import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models.source_backed_agent_api import (
    SourceBackedAgentSessionStartRequest,
)
from app.models.source_backed_material_review import (
    MaterialReviewFinding,
    MaterialReviewProposal,
)
from app.models.source_backed_precheck_input import (
    SourceBackedPrecheckApplication,
)
from app.models.source_backed_user_input import (
    SourceBackedAdjustmentDecision,
    SourceBackedUserResponse,
)
from app.services.source_backed_agent_session import (
    InMemorySourceBackedAgentSessionService,
    SourceBackedSessionConflict,
    SourceBackedSessionNotFound,
    SourceBackedSessionUnavailable,
    build_source_backed_policy_lookup_factory,
    get_source_backed_agent_session_service,
)
from app.services.source_backed_agent_decision_provider import (
    DeterministicSourceBackedDecisionProvider,
)
from app.services.source_backed_material_reviewer import (
    DeterministicStructuredMaterialReviewer,
)


def _application() -> SourceBackedPrecheckApplication:
    return SourceBackedPrecheckApplication.model_validate(
        {
            "task_id": "PRECHECK-V2-WEB-CASE",
            "as_of": "2026-10-24",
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
                "purpose": "参加技术交流活动",
                "scenario": "ordinary_business",
            },
            "transport": {
                "work_item_id": "ITEM-RAIL-01",
                "segments": [
                    {
                        "segment_id": "SEG-OUTBOUND",
                        "transport_mode": "train",
                        "train_service_type": "high_speed_or_intercity_train",
                        "service_class": "second_class_seat",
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
            },
            "meals": {
                "work_item_id": "ITEM-MEAL-01",
                "natural_days": 3,
                "traveler_count": 1,
                "covered_regular_meal_person_count": 1,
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
                        "amount_fen": 8600,
                    }
                ],
            },
            "materials": [
                {
                    "material_id": "MAT-RAIL-001",
                    "work_item_id": "ITEM-RAIL-01",
                    "material_type": "transport_ticket",
                    "present": True,
                },
                {
                    "material_id": "MAT-HOTEL-001",
                    "work_item_id": "ITEM-HOTEL-01",
                    "material_type": "lodging_invoice",
                    "present": True,
                    "key_fields": [
                        {"name": "dates_or_time", "value": True},
                        {"name": "occupant_or_room_count", "value": True},
                        {"name": "unit_price", "value": True},
                    ],
                },
                {
                    "material_id": "MAT-HOTEL-DETAIL-001",
                    "work_item_id": "ITEM-HOTEL-01",
                    "material_type": "lodging_itemized_bill",
                    "present": True,
                },
                {
                    "material_id": "MAT-TAXI-001",
                    "work_item_id": "ITEM-TAXI-01",
                    "material_type": "local_transport_ticket",
                    "present": True,
                },
                {
                    "material_id": "MAT-MEAL-FACTS-001",
                    "work_item_id": "ITEM-MEAL-01",
                    "material_type": "travel_itinerary",
                    "present": True,
                    "key_fields": [
                        {"name": "destination_province", "value": "湖北省"},
                        {"name": "natural_days", "value": 3},
                        {"name": "traveler_count", "value": 1},
                        {
                            "name": "covered_regular_meal_person_count",
                            "value": 1,
                        },
                    ],
                },
            ],
        }
    )


def test_development_session_runs_to_real_adjustment_pause() -> None:
    service = InMemorySourceBackedAgentSessionService()

    snapshot = asyncio.run(
        service.start(
            SourceBackedAgentSessionStartRequest(application=_application())
        )
    )

    assert snapshot.catalog_mode == "development_demo"
    assert snapshot.decision_mode == "deterministic_local"
    assert snapshot.policy_backend == "local_catalog_evidence"
    assert snapshot.material_review_mode == "deterministic_structured"
    assert snapshot.decision_model is None
    assert snapshot.rag_retrieval_calls == 0
    assert snapshot.decision_model_calls == 0
    assert snapshot.material_review_model_calls == 0
    assert "开发演示" in snapshot.safety_notice
    assert snapshot.latest_loop_stop_reason == "awaiting_user_input"
    assert snapshot.state.status == "awaiting_user_input"
    assert snapshot.state.pending_user_request is not None
    assert snapshot.state.pending_user_request.input_kind == (
        "adjustment_confirmation"
    )
    assert len(snapshot.trace_events) > 8
    assert snapshot.trace_events[-1].tool_executed is False
    assert snapshot.state.application == _application()
    assert all(
        item.material_result is not None
        and item.material_result.semantic_review is not None
        for item in snapshot.state.work_items
    )

    fetched = service.get(snapshot.session_id)
    assert fetched == snapshot


def test_session_only_processes_the_single_submitted_lodging_item() -> None:
    payload = _application().model_dump(mode="python")
    payload["submitted_work_item_ids"] = ["ITEM-HOTEL-01"]
    payload["materials"] = [
        material
        for material in payload["materials"]
        if material["work_item_id"] == "ITEM-HOTEL-01"
    ]
    application = SourceBackedPrecheckApplication.model_validate(payload)
    service = InMemorySourceBackedAgentSessionService()

    snapshot = asyncio.run(
        service.start(SourceBackedAgentSessionStartRequest(application=application))
    )

    assert [item.work_item_id for item in snapshot.state.work_items] == [
        "ITEM-HOTEL-01"
    ]
    selected_candidates = [
        next(
            candidate
            for candidate in event.candidates
            if candidate.candidate_id == event.selected_candidate_id
        )
        for event in snapshot.trace_events
    ]
    assert all(
        set(candidate.target_work_item_ids).issubset({"ITEM-HOTEL-01"})
        for candidate in selected_candidates
    )


def test_manual_lodging_facts_are_calculated_before_human_review() -> None:
    async def uncertain_reviewer(request):
        baseline = await DeterministicStructuredMaterialReviewer()(request)
        return MaterialReviewProposal(
            findings=tuple(
                MaterialReviewFinding(
                    condition_id=finding.condition_id,
                    rule_id=finding.rule_id,
                    status="uncertain",
                    rationale="人工补充事实足以测算，但仍需审批人复核。",
                )
                for finding in baseline.findings
            )
        )

    payload = _application().model_dump(mode="python")
    payload["submitted_work_item_ids"] = ["ITEM-HOTEL-01"]
    payload["trip"].update(
        {
            "destination_city": "汕尾市",
            "trip_start": "2026-11-10",
            "trip_end": "2026-11-14",
        }
    )
    payload["lodging"].update(
        {
            "city": "汕尾市",
            "check_in": "2026-11-10",
            "check_out": "2026-11-14",
            "nights": 4,
            "room_count": 1,
            "occupant_count": 2,
            "claimed_amount_fen": 509200,
            "invoice_fields": {
                "dates_present": False,
                "occupant_count_present": False,
                "unit_price_present": False,
            },
            "itemized_bill_or_order_provided": True,
        }
    )
    payload["meals"]["natural_days"] = 5
    payload["materials"] = [
        {
            "material_id": "MAT-HOTEL-001",
            "work_item_id": "ITEM-HOTEL-01",
            "material_type": "lodging_invoice",
            "present": True,
        },
        {
            "material_id": "MANUAL-HOTEL-DETAIL",
            "work_item_id": "ITEM-HOTEL-01",
            "material_type": "lodging_order",
            "present": True,
            "key_fields": [
                {"name": "dates_or_time", "value": True},
                {"name": "check_in", "value": "2026-11-10"},
                {"name": "check_out", "value": "2026-11-14"},
                {"name": "nights", "value": 4},
                {"name": "occupant_or_room_count", "value": True},
                {"name": "occupant_count", "value": 2},
                {"name": "room_count", "value": 1},
                {"name": "unit_price", "value": True},
                {"name": "unit_price_fen", "value": 127300},
            ],
            "user_note": "用户手工补充住宿事实，单价由票据总额和晚数推导。",
            "preprocessing_risk_flags": ["user_declared_fact"],
        },
    ]
    application = SourceBackedPrecheckApplication.model_validate(payload)

    snapshot = asyncio.run(
        InMemorySourceBackedAgentSessionService(
            model_material_reviewer=uncertain_reviewer,
            model_material_review_model="review-test-model",
        ).start(
            SourceBackedAgentSessionStartRequest(
                application=application,
                material_review_mode="model",
            )
        )
    )

    item = snapshot.state.work_items[0]
    assert item.material_result is not None
    assert item.material_result.decision_status == "human_review_required"
    assert item.material_result.semantic_review is not None
    assert item.material_result.semantic_review.outcome == "needs_review"
    assert len(item.material_result.semantic_review.findings) >= 4
    assert all(
        finding.status == "uncertain"
        for finding in item.material_result.semantic_review.findings
    )
    assert item.material_result.allows_provisional_calculation is True
    assert item.calculation_result is not None
    assert item.calculation_result.proposed_confirmable_amount_fen == 320000
    assert item.calculation_result.proposed_adjustment_fen == 189200
    assert snapshot.state.status == "human_review"


def test_partial_material_strategy_continues_other_work_items() -> None:
    payload = _application().model_dump(mode="python")
    payload["materials"] = [
        material
        for material in payload["materials"]
        if material["work_item_id"] != "ITEM-TAXI-01"
    ]
    application = SourceBackedPrecheckApplication.model_validate(payload)
    service = InMemorySourceBackedAgentSessionService()

    snapshot = asyncio.run(
        service.start(
            SourceBackedAgentSessionStartRequest(
                application=application,
                material_gap_strategy="route_to_review",
            )
        )
    )

    by_id = {
        item.work_item_id: item for item in snapshot.state.work_items
    }
    assert by_id["ITEM-TAXI-01"].disposition == "active"
    assert by_id["ITEM-TAXI-01"].material_result is not None
    assert by_id["ITEM-TAXI-01"].material_result.decision_status == (
        "blocked_missing_materials"
    )
    assert by_id["ITEM-RAIL-01"].calculation_result is not None
    assert by_id["ITEM-HOTEL-01"].calculation_result is not None
    assert by_id["ITEM-MEAL-01"].calculation_result is not None
    assert snapshot.state.status == "awaiting_user_input"
    assert snapshot.state.pending_user_request is not None
    assert snapshot.state.pending_user_request.input_kind == (
        "adjustment_confirmation"
    )
    assert snapshot.state.pending_user_request.input_kind != (
        "material_supplement"
    )


def test_development_session_routes_each_policy_lookup_to_bound_sources() -> None:
    service = InMemorySourceBackedAgentSessionService()

    snapshot = asyncio.run(
        service.start(
            SourceBackedAgentSessionStartRequest(application=_application())
        )
    )

    by_category = {item.category: item for item in snapshot.state.work_items}
    assert by_category["transport"].material_policy_result.retrieval_scope_document_ids == (
        "SYSU-008",
    )
    assert by_category["transport"].calculation_policy_result.retrieval_scope_document_ids == (
        "SYSU-005",
    )
    assert by_category["lodging"].material_policy_result.retrieval_scope_document_ids == (
        "SYSU-008",
    )
    assert by_category["lodging"].calculation_policy_result.retrieval_scope_document_ids == (
        "SYSU-006",
    )
    assert by_category["meals"].calculation_policy_result.retrieval_scope_document_ids == (
        "SYSU-007",
        "SYSU-015",
        "SYSU-030",
    )
    assert by_category["local_transport"].calculation_policy_result.retrieval_scope_document_ids == (
        "SYSU-007",
        "SYSU-017",
    )


def test_accepting_all_current_adjustments_resumes_to_local_draft() -> None:
    service = InMemorySourceBackedAgentSessionService()
    paused = asyncio.run(
        service.start(
            SourceBackedAgentSessionStartRequest(application=_application())
        )
    )
    pending = paused.state.pending_user_request
    assert pending is not None
    decisions = []
    for work_item_id in pending.target_work_item_ids:
        item = next(
            item
            for item in paused.state.work_items
            if item.work_item_id == work_item_id
        )
        calculation = item.calculation_result
        assert calculation is not None
        decisions.append(
            SourceBackedAdjustmentDecision(
                work_item_id=work_item_id,
                calculation_id=calculation.calculation_id,
                proposed_adjustment_fen=(
                    calculation.proposed_adjustment_fen
                ),
                accepted=True,
            )
        )

    completed = asyncio.run(
        service.submit_response(
            paused.session_id,
            SourceBackedUserResponse(
                request_id=pending.request_id,
                adjustment_decisions=tuple(decisions),
            ),
        )
    )

    assert completed.latest_loop_stop_reason == "completed"
    assert completed.state.status == "completed"
    assert completed.state.draft_receipt is not None
    assert completed.runs_completed == 2
    assert completed.user_responses_applied == 1
    assert completed.formal_submission_performed is False
    assert completed.payment_performed is False
    assert tuple(event.sequence for event in completed.trace_events) == tuple(
        range(1, len(completed.trace_events) + 1)
    )


def test_governed_source_mode_reviews_every_item_before_human_review() -> None:
    request_counts = {"chat": 0, "metadata": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/chat":
            request_counts["chat"] += 1
            body = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "status": "no_evidence",
                    "question": body["question"],
                    "generation_performed": False,
                    "retrieval_mode": "controlled_hybrid",
                    "evidence": [],
                    "trace": {
                        "allowed_document_ids": body["allowed_document_ids"],
                        "subqueries": [],
                        "anchor_chunk_ids": [],
                        "table_companion_chunk_ids": [],
                        "enumerated_companion_chunk_ids": [],
                        "context_pack_chunk_ids": [],
                    },
                },
            )
        if request.url.path == "/documents/metadata":
            request_counts["metadata"] += 1
            return httpx.Response(200, json=[])
        raise AssertionError(f"unexpected HTTP RAG path: {request.url.path}")

    service = InMemorySourceBackedAgentSessionService(
        policy_lookup_factory=build_source_backed_policy_lookup_factory(
            environment={"AGENT_RAG_BASE_URL": "http://rag.test"},
            transport=httpx.MockTransport(handler),
        )
    )

    snapshot = asyncio.run(
        service.start(
            SourceBackedAgentSessionStartRequest(
                application=_application(),
                catalog_mode="governed_source",
            )
        )
    )

    assert snapshot.catalog_mode == "governed_source"
    assert snapshot.policy_backend == "http_rag"
    assert snapshot.rag_retrieval_calls == 4
    assert snapshot.decision_model_calls == 0
    assert snapshot.material_review_model_calls == 0
    assert "已审核的演示规则执行包" in snapshot.safety_notice
    assert snapshot.latest_loop_stop_reason == "human_review_required"
    assert snapshot.state.status == "human_review"
    assert snapshot.state.draft_receipt is None
    assert all(
        item.material_policy_result is not None
        and item.material_policy_result.status == "no_evidence"
        and item.disposition == "human_review"
        for item in snapshot.state.work_items
    )
    assert len(snapshot.trace_events) == 8
    assert request_counts == {"chat": 4, "metadata": 4}


def test_governed_source_mode_requires_configured_http_rag() -> None:
    service = InMemorySourceBackedAgentSessionService(
        policy_lookup_factory=build_source_backed_policy_lookup_factory(
            environment={}
        )
    )

    with pytest.raises(
        SourceBackedSessionUnavailable,
        match="AGENT_RAG_BASE_URL",
    ):
        asyncio.run(
            service.start(
                SourceBackedAgentSessionStartRequest(
                    application=_application(),
                    catalog_mode="governed_source",
                )
            )
        )


def test_session_rejects_stale_response_and_unknown_session() -> None:
    service = InMemorySourceBackedAgentSessionService()
    paused = asyncio.run(
        service.start(
            SourceBackedAgentSessionStartRequest(application=_application())
        )
    )
    pending = paused.state.pending_user_request
    assert pending is not None
    stale = SourceBackedUserResponse(
        request_id="source-user-00000000000000000000",
        adjustment_decisions=(
            SourceBackedAdjustmentDecision(
                work_item_id=pending.target_work_item_ids[0],
                calculation_id=next(
                    item.calculation_result.calculation_id
                    for item in paused.state.work_items
                    if item.work_item_id == pending.target_work_item_ids[0]
                ),
                proposed_adjustment_fen=next(
                    item.calculation_result.proposed_adjustment_fen
                    for item in paused.state.work_items
                    if item.work_item_id == pending.target_work_item_ids[0]
                ),
                accepted=True,
            ),
        ),
    )

    with pytest.raises(SourceBackedSessionConflict, match="不属于当前请求"):
        asyncio.run(service.submit_response(paused.session_id, stale))
    with pytest.raises(SourceBackedSessionNotFound):
        service.get("missing")


def test_model_mode_requires_an_explicitly_configured_provider() -> None:
    service = InMemorySourceBackedAgentSessionService()

    with pytest.raises(SourceBackedSessionUnavailable, match="尚未配置"):
        asyncio.run(
            service.start(
                SourceBackedAgentSessionStartRequest(
                    application=_application(),
                    decision_mode="model",
                )
            )
        )


def test_model_material_review_requires_an_explicitly_configured_provider() -> None:
    service = InMemorySourceBackedAgentSessionService()

    with pytest.raises(SourceBackedSessionUnavailable, match="材料审查器尚未配置"):
        asyncio.run(
            service.start(
                SourceBackedAgentSessionStartRequest(
                    application=_application(),
                    material_review_mode="model",
                )
            )
        )


def test_model_decision_mode_exposes_model_name_and_real_call_count() -> None:
    class ContractBoundModelStub:
        model_name = "decision-test-model"

        def __init__(self) -> None:
            self._delegate = DeterministicSourceBackedDecisionProvider()

        def __call__(self, context):
            return self._delegate(context)

    snapshot = asyncio.run(
        InMemorySourceBackedAgentSessionService(
            model_decide=ContractBoundModelStub(),
        ).start(
            SourceBackedAgentSessionStartRequest(
                application=_application(),
                decision_mode="model",
            )
        )
    )

    assert snapshot.decision_model == "decision-test-model"
    assert snapshot.decision_model_calls == len(snapshot.trace_events)
    assert snapshot.decision_model_calls > 0


def test_configured_model_material_reviewer_stays_inside_review_contract() -> None:
    async def model_reviewer(request):
        return await DeterministicStructuredMaterialReviewer()(request)

    service = InMemorySourceBackedAgentSessionService(
        model_material_reviewer=model_reviewer,
        model_material_review_model="review-test-model",
    )
    snapshot = asyncio.run(
        service.start(
            SourceBackedAgentSessionStartRequest(
                application=_application(),
                material_review_mode="model",
            )
        )
    )

    assert snapshot.material_review_mode == "model"
    assert snapshot.material_review_model == "review-test-model"
    assert snapshot.material_review_model_calls == 4
    assert snapshot.state.status == "awaiting_user_input"
    assert all(
        item.material_result is not None
        and item.material_result.semantic_review is not None
        and item.material_result.semantic_review.mode == "model"
        for item in snapshot.state.work_items
    )


def test_uncertain_model_material_finding_allows_estimate_then_routes_review() -> None:
    async def uncertain_reviewer(request):
        baseline = await DeterministicStructuredMaterialReviewer()(request)
        if request.work_item_id != "ITEM-RAIL-01" or not baseline.findings:
            return baseline
        first = baseline.findings[0]
        return MaterialReviewProposal(
            findings=(
                MaterialReviewFinding(
                    condition_id=first.condition_id,
                    rule_id=first.rule_id,
                    status="uncertain",
                    rationale="票据文本不足以确认该条件。",
                ),
                *baseline.findings[1:],
            )
        )

    service = InMemorySourceBackedAgentSessionService(
        model_material_reviewer=uncertain_reviewer,
    )
    snapshot = asyncio.run(
        service.start(
            SourceBackedAgentSessionStartRequest(
                application=_application(),
                material_review_mode="model",
            )
        )
    )

    transport = next(
        item for item in snapshot.state.work_items if item.category == "transport"
    )
    # Semantic uncertainty does not block a non-binding amount estimate.
    assert snapshot.state.status == "awaiting_user_input"
    assert transport.material_result.decision_status == "human_review_required"
    assert transport.material_result.semantic_review.outcome == "needs_review"
    assert transport.material_result.allows_provisional_calculation is True
    assert transport.calculation_result is not None
    assert transport.disposition == "active"

    pending = snapshot.state.pending_user_request
    assert pending is not None
    decisions = tuple(
        SourceBackedAdjustmentDecision(
            work_item_id=work_item_id,
            calculation_id=next(
                item.calculation_result.calculation_id
                for item in snapshot.state.work_items
                if item.work_item_id == work_item_id
            ),
            proposed_adjustment_fen=next(
                item.calculation_result.proposed_adjustment_fen
                for item in snapshot.state.work_items
                if item.work_item_id == work_item_id
            ),
            accepted=True,
        )
        for work_item_id in pending.target_work_item_ids
    )
    completed = asyncio.run(
        service.submit_response(
            snapshot.session_id,
            SourceBackedUserResponse(
                request_id=pending.request_id,
                adjustment_decisions=decisions,
            ),
        )
    )
    assert completed.state.status == "human_review"
    completed_transport = next(
        item for item in completed.state.work_items if item.category == "transport"
    )
    assert completed_transport.disposition == "human_review"


def test_session_api_starts_fetches_and_resumes_the_same_v2_state() -> None:
    service = InMemorySourceBackedAgentSessionService()
    app.dependency_overrides[get_source_backed_agent_session_service] = (
        lambda: service
    )
    try:
        with TestClient(app) as client:
            started_response = client.post(
                "/api/precheck/source-backed-agent/sessions",
                json={
                    "application": _application().model_dump(mode="json"),
                    "catalog_mode": "development_demo",
                    "decision_mode": "deterministic_local",
                },
            )
            assert started_response.status_code == 201
            started = started_response.json()
            session_id = started["session_id"]

            fetched_response = client.get(
                f"/api/precheck/source-backed-agent/sessions/{session_id}"
            )
            assert fetched_response.status_code == 200
            assert fetched_response.json() == started

            pending = started["state"]["pending_user_request"]
            decisions = []
            for work_item_id in pending["target_work_item_ids"]:
                item = next(
                    item
                    for item in started["state"]["work_items"]
                    if item["work_item_id"] == work_item_id
                )
                calculation = item["calculation_result"]
                decisions.append(
                    {
                        "work_item_id": work_item_id,
                        "calculation_id": calculation["calculation_id"],
                        "proposed_adjustment_fen": calculation[
                            "proposed_adjustment_fen"
                        ],
                        "accepted": True,
                    }
                )
            completed_response = client.post(
                f"/api/precheck/source-backed-agent/sessions/{session_id}/responses",
                json={
                    "request_id": pending["request_id"],
                    "adjustment_decisions": decisions,
                },
            )
    finally:
        app.dependency_overrides.clear()

    assert completed_response.status_code == 200
    completed = completed_response.json()
    assert completed["state"]["status"] == "completed"
    assert completed["state"]["draft_receipt"] is not None
    assert completed["user_responses_applied"] == 1


def test_session_api_maps_missing_conflict_and_unavailable_errors() -> None:
    service = InMemorySourceBackedAgentSessionService()
    app.dependency_overrides[get_source_backed_agent_session_service] = (
        lambda: service
    )
    try:
        with TestClient(app) as client:
            missing = client.get(
                "/api/precheck/source-backed-agent/sessions/missing"
            )
            model_unavailable = client.post(
                "/api/precheck/source-backed-agent/sessions",
                json={
                    "application": _application().model_dump(mode="json"),
                    "decision_mode": "model",
                },
            )
            started = client.post(
                "/api/precheck/source-backed-agent/sessions",
                json={
                    "application": _application().model_dump(mode="json"),
                },
            ).json()
            stale = client.post(
                "/api/precheck/source-backed-agent/sessions/"
                f"{started['session_id']}/responses",
                json={
                    "request_id": "source-user-00000000000000000000",
                    "adjustment_decisions": [
                        {
                            "work_item_id": "ITEM-HOTEL-01",
                            "calculation_id": (
                                "source-calculation-00000000000000000000"
                            ),
                            "proposed_adjustment_fen": 1,
                            "accepted": True,
                        }
                    ],
                },
            )
    finally:
        app.dependency_overrides.clear()

    assert missing.status_code == 404
    assert model_unavailable.status_code == 503
    assert stale.status_code == 409


def test_source_backed_session_api_is_documented_in_openapi() -> None:
    with TestClient(app) as client:
        document = client.get("/openapi.json").json()

    paths = document["paths"]
    assert "/api/precheck/source-backed-agent/sessions" in paths
    assert (
        "/api/precheck/source-backed-agent/sessions/{session_id}/responses"
        in paths
    )
    response_schema = paths[
        "/api/precheck/source-backed-agent/sessions"
    ]["post"]["responses"]["201"]["content"]["application/json"]["schema"]
    assert response_schema == {
        "$ref": "#/components/schemas/SourceBackedAgentSessionSnapshot"
    }
