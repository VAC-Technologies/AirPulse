"""Mocked automated tests for the Open-Meteo Air Quality Forecast API client."""

import httpx

from backend.app.config.zones import get_zone_by_id
from backend.app.ingestion.openmeteo_air_quality_client import (
    DEFAULT_AIR_QUALITY_VARIABLES,
    OpenMeteoAirQualityClient,
)
from backend.app.ingestion.schemas import DataClassification, FetchStatus

# MOCK DATA FIXTURE FOR TESTING ONLY (NOT REAL AIR QUALITY DATA)
MOCK_AIR_QUALITY_PAYLOAD = {
    "latitude": 12.97,
    "longitude": 77.75,
    "timezone": "Asia/Kolkata",
    "hourly_units": {
        "time": "iso8601",
        "pm2_5": "µg/m³",
        "pm10": "µg/m³",
        "nitrogen_dioxide": "µg/m³",
        "sulphur_dioxide": "µg/m³",
        "ozone": "µg/m³",
        "carbon_monoxide": "µg/m³",
        "european_aqi": "EAQI",
        "us_aqi": "USAQI",
    },
    "hourly": {
        "time": ["2026-12-09T12:00", "2026-12-09T13:00"],
        "pm2_5": [42.1, None],
        "pm10": [68.4, 70.0],
        "nitrogen_dioxide": [19.2, 20.1],
        "sulphur_dioxide": [5.4, 5.1],
        "ozone": [51.0, 53.5],
        "carbon_monoxide": [310.0, 315.0],
        "european_aqi": [48, 49],
        "us_aqi": [117, None],
    },
}


def _make_mock_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_openmeteo_air_quality_variables_classification_and_missing_values() -> None:
    """Verify variables requested, MODEL_FORECAST classification, and preserved nulls."""
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["params"] = dict(request.url.params)
        return httpx.Response(200, json=MOCK_AIR_QUALITY_PAYLOAD)

    zone = get_zone_by_id("whitefield")
    client = OpenMeteoAirQualityClient(http_client=_make_mock_client(handler))
    result = client.fetch_zone_air_quality(zone, forecast_days=1)

    assert captured["path"] == "/v1/air-quality"
    assert captured["params"]["hourly"] == ",".join(DEFAULT_AIR_QUALITY_VARIABLES)
    assert result.status == FetchStatus.SUCCESS
    assert result.data_classification == DataClassification.MODEL_FORECAST
    assert result.metadata["is_model_generated"] is True

    pm25_records = [r for r in result.records if r.parameter == "pm2_5"]
    assert len(pm25_records) == 2
    assert pm25_records[0].value == 42.1
    assert pm25_records[0].unit == "µg/m³"
    assert pm25_records[0].data_type == DataClassification.MODEL_FORECAST
    assert pm25_records[0].metadata["is_model_generated"] is True

    # Null values must be preserved as None and classified as MISSING_DATA
    assert pm25_records[1].value is None
    assert pm25_records[1].data_type == DataClassification.MISSING_DATA
    assert pm25_records[1].metadata["is_model_generated"] is True


def test_openmeteo_air_quality_multiple_zones_and_error_handling() -> None:
    """Verify multi-zone helper and graceful handling of API errors."""
    def handler(request: httpx.Request) -> httpx.Response:
        if float(request.url.params["latitude"]) > 13.0:
            return httpx.Response(502, json={"error": "bad gateway"})
        return httpx.Response(200, json=MOCK_AIR_QUALITY_PAYLOAD)

    hebbal = get_zone_by_id("hebbal")
    electronic_city = get_zone_by_id("electronic_city")
    client = OpenMeteoAirQualityClient(http_client=_make_mock_client(handler))

    results = client.fetch_multiple_zones_air_quality([hebbal, electronic_city])
    assert results["hebbal"].status == FetchStatus.API_FAILURE
    assert results["hebbal"].data_classification == DataClassification.API_FAILURE
    assert results["electronic_city"].status == FetchStatus.SUCCESS
