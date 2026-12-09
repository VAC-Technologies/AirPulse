"""Mocked automated tests for the Open-Meteo Weather Forecast API client."""

import httpx

from backend.app.config.zones import get_zone_by_id
from backend.app.ingestion.openmeteo_weather_client import (
    DEFAULT_WEATHER_VARIABLES,
    OpenMeteoWeatherClient,
)
from backend.app.ingestion.schemas import DataClassification, FetchStatus

# MOCK DATA FIXTURE FOR TESTING ONLY (NOT REAL WEATHER DATA)
MOCK_WEATHER_PAYLOAD = {
    "latitude": 12.97,
    "longitude": 77.59,
    "timezone": "Asia/Kolkata",
    "hourly_units": {
        "time": "iso8601",
        "temperature_2m": "°C",
        "relative_humidity_2m": "%",
        "wind_speed_10m": "km/h",
        "wind_direction_10m": "°",
        "surface_pressure": "hPa",
        "precipitation": "mm",
    },
    "hourly": {
        "time": ["2026-12-09T12:00", "2026-12-09T13:00"],
        "temperature_2m": [26.4, 27.1],
        "relative_humidity_2m": [55, 52],
        "wind_speed_10m": [11.2, 12.0],
        "wind_direction_10m": [95, 100],
        "surface_pressure": [915.3, 914.8],
        "precipitation": [0.0, None],
    },
}


def _make_mock_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_openmeteo_weather_request_and_parsing() -> None:
    """Verify Open-Meteo weather query params and normalized hourly record output."""
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["params"] = dict(request.url.params)
        return httpx.Response(200, json=MOCK_WEATHER_PAYLOAD)

    zone = get_zone_by_id("central_bengaluru")
    client = OpenMeteoWeatherClient(http_client=_make_mock_client(handler))
    result = client.fetch_zone_weather(zone, forecast_days=1)

    assert captured["path"] == "/v1/forecast"
    assert float(captured["params"]["latitude"]) == zone.latitude
    assert float(captured["params"]["longitude"]) == zone.longitude
    assert captured["params"]["hourly"] == ",".join(DEFAULT_WEATHER_VARIABLES)
    assert captured["params"]["timezone"] == "Asia/Kolkata"

    assert result.status == FetchStatus.SUCCESS
    assert result.zone_id == "central_bengaluru"
    assert len(result.records) == 2 * len(DEFAULT_WEATHER_VARIABLES)

    precip_second = [
        r for r in result.records if r.parameter == "precipitation" and r.value is None
    ]
    assert len(precip_second) == 1
    assert precip_second[0].data_type == DataClassification.MISSING_DATA


def test_openmeteo_weather_http_error() -> None:
    """Verify HTTP error returns API_FAILURE."""
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"reason": "Service unavailable"})

    zone = get_zone_by_id("hebbal")
    client = OpenMeteoWeatherClient(http_client=_make_mock_client(handler))
    result = client.fetch_zone_weather(zone)
    assert result.status == FetchStatus.API_FAILURE
    assert result.error is not None
    assert result.error.error_type == "http_error"
    assert result.error.status_code == 503


def test_openmeteo_weather_timeout_error() -> None:
    """Verify timeout exception returns timeout_error API_FAILURE."""
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timeout", request=request)

    zone = get_zone_by_id("whitefield")
    client = OpenMeteoWeatherClient(http_client=_make_mock_client(handler))
    result = client.fetch_zone_weather(zone)
    assert result.status == FetchStatus.API_FAILURE
    assert result.error is not None
    assert result.error.error_type == "timeout_error"


def test_openmeteo_weather_invalid_json() -> None:
    """Verify non-JSON response returns invalid_json API_FAILURE."""
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not-json")

    zone = get_zone_by_id("peenya")
    client = OpenMeteoWeatherClient(http_client=_make_mock_client(handler))
    result = client.fetch_zone_weather(zone)
    assert result.status == FetchStatus.API_FAILURE
    assert result.error is not None
    assert result.error.error_type == "invalid_json"
