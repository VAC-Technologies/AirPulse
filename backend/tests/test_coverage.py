"""Mocked automated tests for the Bengaluru OpenAQ station coverage audit."""

import math

import httpx

from backend.app.config import Settings
from backend.app.config.zones import get_zone_by_id
from backend.app.ingestion.coverage import audit_bengaluru_coverage, haversine_distance_km
from backend.app.ingestion.openaq_client import OpenAQClient
from backend.app.ingestion.schemas import CoverageStatus, FetchStatus

# MOCK STATION PAYLOAD FOR COVERAGE AUDIT TESTING ONLY
MOCK_COVERAGE_LOCATIONS = {
    "meta": {"name": "openaq-api", "page": 1, "limit": 100, "found": 1},
    "results": [
        {
            "id": 4201,
            "name": "Mock Central Bengaluru Station",
            "locality": "Bengaluru",
            "timezone": "Asia/Kolkata",
            "provider": {"id": 1, "name": "MockCPCB"},
            "owner": {"id": 2, "name": "MockKSPCB"},
            "coordinates": {"latitude": 12.9716, "longitude": 77.5946},
            "sensors": [
                {"id": 1, "name": "pm25", "parameter": {"id": 2, "name": "pm25", "units": "µg/m³"}},
                {"id": 2, "name": "no2", "parameter": {"id": 5, "name": "no2", "units": "µg/m³"}},
            ],
        }
    ],
}


def _make_mock_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_haversine_distance_calculation() -> None:
    """Verify Haversine returns 0 for identical coordinates and accurate km distances."""
    assert haversine_distance_km(12.9716, 77.5946, 12.9716, 77.5946) == 0.0

    hebbal = get_zone_by_id("hebbal")
    central = get_zone_by_id("central_bengaluru")
    dist = haversine_distance_km(
        hebbal.latitude,
        hebbal.longitude,
        central.latitude,
        central.longitude,
    )
    assert math.isclose(dist, 7.14, abs_tol=0.2)


def test_coverage_audit_within_and_outside_radius() -> None:
    """Verify nearest station, pollutant list, and within/outside radius classification."""
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=MOCK_COVERAGE_LOCATIONS)

    openaq = OpenAQClient(api_key="mock-key", http_client=_make_mock_client(handler))
    zones = [
        get_zone_by_id("central_bengaluru"),  # 0 km from mock station
        get_zone_by_id("electronic_city"),    # ~15.7 km from mock station
    ]
    report = audit_bengaluru_coverage(openaq, zones=zones, search_radius_km=5.0)

    assert report.openaq_status == FetchStatus.SUCCESS
    assert report.total_stations_discovered == 1

    central_res, ecity_res = report.zones
    assert central_res.coverage_status == CoverageStatus.AVAILABLE_WITHIN_RADIUS
    assert central_res.nearest_station_id == 4201
    assert central_res.distance_km == 0.0
    assert central_res.pollutants == ["no2", "pm25"]
    assert central_res.provider_name == "MockCPCB"

    assert ecity_res.coverage_status == CoverageStatus.OUTSIDE_SEARCH_RADIUS
    assert ecity_res.nearest_station_id == 4201
    assert ecity_res.distance_km is not None and ecity_res.distance_km > 5.0
    assert ecity_res.stations_within_radius_count == 0


def test_coverage_audit_no_station_found() -> None:
    """Verify empty OpenAQ response classifies all zones as NO_STATION_FOUND."""
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"meta": {"found": 0}, "results": []})

    openaq = OpenAQClient(api_key="mock-key", http_client=_make_mock_client(handler))
    report = audit_bengaluru_coverage(openaq, search_radius_km=10.0)

    assert report.openaq_status == FetchStatus.EMPTY
    assert len(report.zones) == 10
    assert all(z.coverage_status == CoverageStatus.NO_STATION_FOUND for z in report.zones)


def test_coverage_audit_api_failure_and_missing_key_marked_unverified() -> None:
    """Verify API failure or missing key marks zones UNVERIFIED, never NO_STATION_FOUND."""
    def failing_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"detail": "down"})

    failing_client = OpenAQClient(api_key="mock-key", http_client=_make_mock_client(failing_handler))
    failed_report = audit_bengaluru_coverage(failing_client)

    assert failed_report.openaq_status == FetchStatus.API_FAILURE
    assert len(failed_report.zones) == 10
    assert all(z.coverage_status == CoverageStatus.UNVERIFIED for z in failed_report.zones)

    no_key_client = OpenAQClient(
        settings=Settings(
            app_name="AirPulse",
            app_env="test",
            database_url="sqlite:///./test.db",
            openaq_api_key=None,
        )
    )
    assert not no_key_client.is_configured
    unverified_report = audit_bengaluru_coverage(no_key_client)
    assert unverified_report.openaq_status == FetchStatus.MISSING_API_KEY
    assert all(z.coverage_status == CoverageStatus.UNVERIFIED for z in unverified_report.zones)
