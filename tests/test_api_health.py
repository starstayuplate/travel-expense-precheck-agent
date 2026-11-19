from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_health_reports_only_web_process_liveness() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "agent-api",
    }


def test_health_is_documented_in_openapi() -> None:
    response = client.get("/openapi.json")

    assert response.status_code == 200
    assert "/health" in response.json()["paths"]
