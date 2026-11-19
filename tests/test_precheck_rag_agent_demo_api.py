from fastapi.testclient import TestClient

from app.main import app


def test_precheck_demo_api_returns_the_validated_comparison() -> None:
    with TestClient(app) as client:
        response = client.get("/api/precheck/rag-agent-demo")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    payload = response.json()
    assert payload["schema_version"] == "precheck-rag-agent-demo-1"
    assert payload["fixture_id"] == "PRECHECK-AGENT-01"
    assert payload["data_classification"] == (
        "fully_synthetic_development_fixture"
    )

    assert payload["rag"]["mode"] == "rag_single_question"
    assert payload["rag"]["terminal_after_answer"] is True
    assert payload["rag"]["maintained_work_item_count"] == 0
    assert payload["rag"]["draft_created"] is False
    assert len(payload["rag"]["citations"]) == 1

    agent = payload["agent"]
    assert agent["mode"] == "agent_whole_task"
    assert agent["completed"] is True
    assert len(agent["decisions"]) == 12
    assert len(agent["user_interactions"]) == 2
    assert len(agent["work_items"]) == 4
    assert agent["total_confirmable_amount_fen"] == 171_000
    assert agent["total_adjustment_amount_fen"] == 28_000
    assert agent["formal_submission_performed"] is False
    assert agent["payment_performed"] is False


def test_precheck_demo_api_is_deterministic_and_read_only() -> None:
    with TestClient(app) as client:
        first = client.get("/api/precheck/rag-agent-demo")
        second = client.get("/api/precheck/rag-agent-demo")

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json() == second.json()


def test_precheck_demo_api_contract_is_documented_in_openapi() -> None:
    with TestClient(app) as client:
        document = client.get("/openapi.json").json()

    operation = document["paths"]["/api/precheck/rag-agent-demo"]["get"]
    response_schema = operation["responses"]["200"]["content"][
        "application/json"
    ]["schema"]
    assert response_schema == {
        "$ref": "#/components/schemas/PrecheckRagAgentDemoReport"
    }
