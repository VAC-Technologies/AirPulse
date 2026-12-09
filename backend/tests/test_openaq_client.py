"""Mocked automated tests for the OpenAQ API v3 client."""

from datetime import datetime, timezone

import httpx

from backend.app.config import Settings
from backend.app.config.zones import get_zone_by_id
from backend.app.ingestion.openaq_client import OpenAQClient
from backend.app.ingestion.schemas import DataClassification, FetchStatus

# MOCK DATA FIXTURES FOR TESTING ONLY (NOT REAL MONITORING DATA)
MOCK_LOCATIONS_PAYLOAD = {
    "meta": {"name": "openaq-api", "page": 1, "limit": 100, "found": 1},
    "results": [
        {
            "id": 9901,
            "name": "Mock Bengaluru Station",
            "locality": "Bengaluru",
            "timezone": "Asia/Kolkata",
            "country": {"id": 9, "code": "IN", "name": "India"},
            "provider": {"id": 1, "name": "MockProvider"},
            "owner": {"id": 2, "name": "MockBoard"},
            "isMobile": False,
            "isMonitor": True,
            "coordinates": {"latitude": 12.9716, "longitude": 77.5946},
            "sensors": [
                {
                    "id": 5001,
                    "name": "pm25 µg/m³",
                    "parameter": {
                        "id": 2,
                        "name": "pm25",
                        "units": "µg/m³",
                        "displayName": "PM2.5",
                    },
                }
            ],
        }
    ],
}

MOCK_LATEST_PAYLOAD = {
    "meta": {"name": "openaq-api", "page": 1, "limit": 100, "found": 1},
    "results": [
        {
            "sensorsId": 5001,
            "locationsId": 9901,
            "value": 34.2,
            "datetime": {"utc": "2026-12-09T10:00:00Z", "local": "2026-12-09T15:30:00+05:30"},
            "coordinates": {"latitude": 12.9716, "longitude": 77.5946},
        }
    ],
}

MOCK_SENSOR_MEASUREMENTS_PAYLOAD = {
    "meta": {"name": "openaq-api", "page": 1, "limit": 100, "found": 2},
    "results": [
        {
            "value": 28.5,
            "flagInfo": {"hasFlags": False},
            "parameter": {"id": 2, "name": "pm25", "units": "µg/m³", "displayName": "PM2.5"},
            "period": {
                "label": "1 hour",
                "interval": "1h",
                "datetimeFrom": {"utc": "2026-12-09T08:00:00Z"},
                "datetimeTo": {"utc": "2026-12-09T09:00:00Z"},
            },
            "coordinates": None,
        },
        {
            "value": None,
            "flagInfo": {"hasFlags": True},
            "parameter": {"id": 2, "name": "pm25", "units": "µg/m³", "displayName": "PM2.5"},
            "period": {
                "label": "1 hour",
                "interval": "1h",
                "datetimeFrom": {"utc": "2026-12-09T09:00:00Z"},
                "datetimeTo": {"utc": "2026-12-09T10:00:00Z"},
            },
            "coordinates": None,
        },
    ],
}


def _make_mock_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_openaq_locations_request_header_and_parsing() -> None:
    """Verify /v3/locations sends X-API-Key header, bbox params, and parses stations."""
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["path"] = request.url.path
        captured["params"] = dict(request.url.params)
        captured["api_key"] = request.headers.get("X-API-Key")
        return httpx.Response(200, json=MOCK_LOCATIONS_PAYLOAD)

    client = OpenAQClient(
        api_key="mock-secret-key",
        base_url="https://api.openaq.org/v3",
        http_client=_make_mock_client(handler),
    )
    result = client.find_locations((77.4, 12.8, 77.8, 13.2), limit=50)

    assert result.status == FetchStatus.SUCCESS
    assert captured["path"] == "/v3/locations"
    assert captured["params"]["bbox"] == "77.4000,12.8000,77.8000,13.2000"
    assert captured["params"]["limit"] == "50"
    assert captured["params"]["page"] == "1"
    assert captured["api_key"] == "mock-secret-key"
    assert len(result.locations) == 1
    assert result.locations[0].location_id == 9901
    assert result.locations[0].sensors[0].parameter_name == "pm25"


def test_openaq_latest_and_sensor_measurements_parsing() -> None:
    """Verify /latest and /sensors/{id}/measurements parse ground observations and nulls."""
    captured_paths: list[str] = []
    captured_params: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_paths.append(request.url.path)
        captured_params.append(dict(request.url.params))
        if request.url.path == "/v3/locations/9901/latest":
            return httpx.Response(200, json=MOCK_LATEST_PAYLOAD)
        if request.url.path == "/v3/sensors/5001/measurements":
            return httpx.Response(200, json=MOCK_SENSOR_MEASUREMENTS_PAYLOAD)
        return httpx.Response(404, json={"detail": "not found"})

    zone = get_zone_by_id("central_bengaluru")
    client = OpenAQClient(
        api_key="mock-key",
        http_client=_make_mock_client(handler),
    )

    latest = client.get_latest_measurements(
        9901,
        zone=zone,
        sensor_parameter_map={5001: ("pm25", "µg/m³")},
    )
    assert latest.status == FetchStatus.SUCCESS
    assert len(latest.records) == 1
    assert latest.records[0].value == 34.2
    assert latest.records[0].parameter == "pm25"
    assert latest.records[0].data_type == DataClassification.GROUND_OBSERVATION

    dt_from = datetime(2026, 12, 9, 8, 0, tzinfo=timezone.utc)
    dt_to = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)
    windowed = client.get_sensor_measurements(5001, dt_from, dt_to, zone=zone, station_id=9901)
    assert windowed.status == FetchStatus.SUCCESS
    assert len(windowed.records) == 2
    assert windowed.records[0].value == 28.5
    assert windowed.records[0].data_type == DataClassification.GROUND_OBSERVATION
    assert windowed.records[1].value is None
    assert windowed.records[1].data_type == DataClassification.MISSING_DATA
    assert captured_paths == ["/v3/locations/9901/latest", "/v3/sensors/5001/measurements"]
    assert captured_params[1]["datetime_from"] == "2026-12-09T08:00:00Z"
    assert captured_params[1]["datetime_to"] == "2026-12-09T10:00:00Z"


def test_openaq_missing_api_key_handled_gracefully() -> None:
    """Verify missing or placeholder API key does not raise and returns MISSING_API_KEY."""
    settings_without_key = Settings(
        app_name="AirPulse",
        app_env="test",
        database_url="sqlite:///./test.db",
        openaq_api_key=None,
    )
    client = OpenAQClient(settings=settings_without_key)
    assert not client.is_configured

    result = client.find_locations((77.4, 12.8, 77.8, 13.2))
    assert result.status == FetchStatus.MISSING_API_KEY
    assert result.error is not None
    assert result.error.error_type == "missing_api_key"


def test_openaq_http_error_handling() -> None:
    """Verify HTTP 500 error produces structured API_FAILURE."""
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"message": "Internal Server Error"})

    client = OpenAQClient(api_key="mock-key", http_client=_make_mock_client(handler))
    result = client.find_locations((77.4, 12.8, 77.8, 13.2))
    assert result.status == FetchStatus.API_FAILURE
    assert result.error is not None
    assert result.error.error_type == "http_error"
    assert result.error.status_code == 500


def test_openaq_timeout_error_handling() -> None:
    """Verify timeout exception produces structured timeout_error API_FAILURE."""
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    client = OpenAQClient(api_key="mock-key", http_client=_make_mock_client(handler))
    result = client.get_location_details(9901)
    assert result.status == FetchStatus.API_FAILURE
    assert result.error is not None
    assert result.error.error_type == "timeout_error"


def test_openaq_invalid_json_handling() -> None:
    """Verify malformed JSON response produces structured invalid_json API_FAILURE."""
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>not json</html>")

    client = OpenAQClient(api_key="mock-key", http_client=_make_mock_client(handler))
    result = client.get_location_sensors(9901)
    assert result.status == FetchStatus.API_FAILURE
    assert result.error is not None
    assert result.error.error_type == "invalid_json"


def test_openaq_empty_response_handling() -> None:
    """Verify empty results array returns FetchStatus.EMPTY without error."""
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"meta": {"page": 1, "limit": 100, "found": 0}, "results": []},
        )

    client = OpenAQClient(api_key="mock-key", http_client=_make_mock_client(handler))
    result = client.find_locations((77.4, 12.8, 77.8, 13.2))
    assert result.status == FetchStatus.EMPTY
    assert result.is_success
    assert result.locations == []
