from unittest.mock import MagicMock, Mock

from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError

from production_ai_engineering_tool_integration import main
from production_ai_engineering_tool_integration.main import app


def test_health_live_returns_ok() -> None:
    with TestClient(app) as client:
        response = client.get("/health/live")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_api_docs_are_not_public() -> None:
    with TestClient(app) as client:
        docs_response = client.get("/docs")
        schema_response = client.get("/openapi.json")

    assert docs_response.status_code == 404
    assert schema_response.status_code == 404


def test_mcp_endpoint_requires_authentication() -> None:
    with TestClient(app) as client:
        response = client.post("/mcp/", json={})

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_health_ready_returns_ok(monkeypatch) -> None:
    connection = MagicMock()
    connect = MagicMock()
    connect.return_value.__enter__.return_value = connection
    monkeypatch.setattr(main.engine, "connect", connect)

    with TestClient(app) as client:
        response = client.get("/health/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    connection.execute.assert_called_once()


def test_health_ready_returns_503_when_database_fails(monkeypatch) -> None:
    connect = Mock(side_effect=SQLAlchemyError("database unavailable"))
    monkeypatch.setattr(main.engine, "connect", connect)

    with TestClient(app) as client:
        response = client.get("/health/ready")

    assert response.status_code == 503
    assert response.json() == {"detail": "database unavailable"}
