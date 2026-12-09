"""Automated tests for the AirPulse FastAPI application and health endpoint."""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)


def test_app_imports_successfully() -> None:
    """Verify that the FastAPI application instance imports and initializes."""
    assert isinstance(app, FastAPI)
    assert app.title == "AirPulse API"
    assert app.version == "0.1.0"


def test_health_endpoint_responds_successfully() -> None:
    """Verify that GET /health completes and returns valid JSON."""
    response = client.get("/health")
    assert response.is_success
    assert response.headers["content-type"].startswith("application/json")


def test_health_endpoint_returns_http_200() -> None:
    """Verify that GET /health returns HTTP status code 200."""
    response = client.get("/health")
    assert response.status_code == 200


def test_health_endpoint_returns_expected_json() -> None:
    """Verify that GET /health returns the expected health payload."""
    response = client.get("/health")
    assert response.json() == {
        "status": "healthy",
        "application": "AirPulse",
        "version": "0.1.0",
    }
