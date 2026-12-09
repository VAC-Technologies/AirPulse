"""Mocked automated tests for M2 retries, incremental OpenAQ, and orchestration."""

from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path

import httpx

from backend.app.config import Settings
from backend.app.config.zones import get_all_zones, get_zone_by_id
from backend.app.ingestion.bronze_storage import BronzeStorage, read_bronze_json
from backend.app.ingestion.openaq_client import OpenAQClient
from backend.app.ingestion.openmeteo_air_quality_client import OpenMeteoAirQualityClient
from backend.app.ingestion.openmeteo_weather_client import OpenMeteoWeatherClient
from backend.app.ingestion.orchestrator import IngestionOrchestrator
from backend.app.ingestion.retry import RetryPolicy, execute_with_retry
from backend.app.ingestion.schemas import APIErrorInfo, IngestionTaskStatus


def _mock_http_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _make_weather_payload(lat: float, lon: float) -> dict:
    return {
        "latitude": lat,
        "longitude": lon,
        "timezone": "Asia/Kolkata",
        "hourly_units": {"temperature_2m": "°C"},
        "hourly": {
            "time": ["2026-12-09T10:00"],
            "temperature_2m": [25.0],
        },
    }


def _make_aq_payload(lat: float, lon: float) -> dict:
    return {
        "latitude": lat,
        "longitude": lon,
        "timezone": "Asia/Kolkata",
        "hourly_units": {"pm2_5": "µg/m³"},
        "hourly": {
            "time": ["2026-12-09T10:00"],
            "pm2_5": [41.2],
        },
    }


def test_retry_exponential_backoff_and_non_retryable_errors() -> None:
    """Verify transient errors retry with exponential backoff while 401 stops immediately."""
    sleep_delays: list[float] = []
    attempts = {"count": 0}

    def flaky_call() -> tuple[str | None, APIErrorInfo | None]:
        attempts["count"] += 1
        if attempts["count"] < 3:
            return None, APIErrorInfo(error_type="http_error", message="503", status_code=503)
        return "ok", None

    result, total_attempts = execute_with_retry(
        flaky_call,
        policy=RetryPolicy(max_retries=3, base_delay_seconds=1.0, max_delay_seconds=10.0),
        extract_error=lambda item: item[1],
        sleep_fn=sleep_delays.append,
        operation_name="test_flaky",
    )
    assert result == ("ok", None)
    assert total_attempts == 3
    assert sleep_delays == [1.0, 2.0]

    auth_attempts = {"count": 0}
    auth_sleeps: list[float] = []

    def unauthorized_call() -> tuple[None, APIErrorInfo]:
        auth_attempts["count"] += 1
        return None, APIErrorInfo(error_type="http_error", message="401", status_code=401)

    _, count = execute_with_retry(
        unauthorized_call,
        policy=RetryPolicy(max_retries=3, base_delay_seconds=1.0),
        extract_error=lambda item: item[1],
        sleep_fn=auth_sleeps.append,
        operation_name="test_auth",
    )
    assert count == 1
    assert auth_sleeps == []


def test_incremental_openaq_overlap_window_and_deduplication(tmp_path: Path) -> None:
    """Verify overlapping OpenAQ time windows preserve timestamps and prevent duplicates."""
    seen_windows: list[tuple[str, str]] = []
    run_counter = {"cycle": 0}

    def openaq_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v3/locations":
            return httpx.Response(
                200,
                json={
                    "meta": {"page": 1, "limit": 100, "found": 1},
                    "results": [
                        {
                            "id": 9901,
                            "name": "Mock Central Station",
                            "coordinates": {"latitude": 12.9716, "longitude": 77.5946},
                            "sensors": [
                                {
                                    "id": 5001,
                                    "name": "pm25",
                                    "parameter": {"id": 2, "name": "pm25", "units": "µg/m³"},
                                }
                            ],
                        }
                    ],
                },
            )
        if request.url.path == "/v3/sensors/5001/measurements":
            seen_windows.append(
                (request.url.params["datetime_from"], request.url.params["datetime_to"])
            )
            results = [
                {
                    "value": 30.0,
                    "parameter": {"id": 2, "name": "pm25", "units": "µg/m³"},
                    "period": {
                        "datetimeFrom": {"utc": "2026-12-09T09:00:00Z"},
                        "datetimeTo": {"utc": "2026-12-09T10:00:00Z"},
                    },
                }
            ]
            if run_counter["cycle"] == 2:
                # Simulate overlap returning the 10:00 record again plus a new 11:00 record
                results.append(
                    {
                        "value": 33.5,
                        "parameter": {"id": 2, "name": "pm25", "units": "µg/m³"},
                        "period": {
                            "datetimeFrom": {"utc": "2026-12-09T10:00:00Z"},
                            "datetimeTo": {"utc": "2026-12-09T11:00:00Z"},
                        },
                    }
                )
            return httpx.Response(
                200,
                json={"meta": {"page": 1, "limit": 100, "found": len(results)}, "results": results},
            )
        return httpx.Response(404)

    clock_times = [
        datetime(2026, 12, 9, 10, 15, tzinfo=timezone.utc),
        datetime(2026, 12, 9, 11, 15, tzinfo=timezone.utc),
    ]
    current_clock = {"idx": 0}

    def fake_clock() -> datetime:
        return clock_times[current_clock["idx"]]

    settings = Settings(
        app_name="AirPulse",
        app_env="test",
        database_url="sqlite:///./test.db",
        openaq_api_key="mock-openaq-secret-key",
        ingestion_overlap_minutes=60,
        ingestion_lookback_hours=24,
        ingestion_max_retries=1,
        ingestion_retry_backoff_seconds=0.1,
        bronze_data_dir=str(tmp_path / "bronze"),
        openaq_coverage_radius_km=10.0,
    )
    orchestrator = IngestionOrchestrator(
        settings=settings,
        openaq_client=OpenAQClient(
            settings=settings,
            http_client=_mock_http_client(openaq_handler),
        ),
        bronze_storage=BronzeStorage(
            base_dir=tmp_path / "bronze",
            secrets_to_redact=("mock-openaq-secret-key",),
        ),
        sleep_fn=lambda _s: None,
        clock_fn=fake_clock,
    )

    central = get_zone_by_id("central_bengaluru")
    run_counter["cycle"] = 1
    current_clock["idx"] = 0
    first_summary = orchestrator.ingest_openaq(zones=[central], run_id="run-1")
    assert first_summary.status == IngestionTaskStatus.SUCCESS
    assert first_summary.total_records_fetched == 1
    assert first_summary.total_records_written == 1
    assert first_summary.total_duplicates_skipped == 0
    # First cycle uses 24-hour lookback
    assert seen_windows[0] == ("2026-12-08T10:15:00Z", "2026-12-09T10:15:00Z")

    run_counter["cycle"] = 2
    current_clock["idx"] = 1
    second_summary = orchestrator.ingest_openaq(zones=[central], run_id="run-2")
    assert second_summary.status == IngestionTaskStatus.SUCCESS
    assert second_summary.total_records_fetched == 2
    assert second_summary.total_records_written == 1
    assert second_summary.total_duplicates_skipped == 1
    # Second cycle uses watermark (10:00Z) minus 60m overlap = 09:00Z
    assert seen_windows[1] == ("2026-12-09T09:00:00Z", "2026-12-09T11:15:00Z")

    bronze_path = Path(second_summary.zone_summaries[0].bronze_file or "")
    bronze_doc = read_bronze_json(bronze_path)
    assert bronze_doc is not None
    assert bronze_doc["records_written"] == 1
    assert bronze_doc["duplicates_skipped"] == 1


def test_independent_providers_partial_failure_and_all_ten_zones(
    tmp_path: Path,
    caplog,
) -> None:
    """Verify OpenAQ failure does not block Open-Meteo, partial zone errors work, and secrets stay hidden."""
    caplog.set_level(logging.INFO)
    secret_key = "top-secret-openaq-token-42"

    def failing_openaq(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"message": f"upstream error {secret_key}"})

    def weather_handler(request: httpx.Request) -> httpx.Response:
        lat = float(request.url.params["latitude"])
        lon = float(request.url.params["longitude"])
        # Fail only Yelahanka (~13.1007) permanently; all other 9 zones succeed
        if abs(lat - 13.1007) < 0.001:
            return httpx.Response(500, json={"reason": "zone failure"})
        return httpx.Response(200, json=_make_weather_payload(lat, lon))

    def aq_handler(request: httpx.Request) -> httpx.Response:
        lat = float(request.url.params["latitude"])
        lon = float(request.url.params["longitude"])
        return httpx.Response(200, json=_make_aq_payload(lat, lon))

    settings = Settings(
        app_name="AirPulse",
        app_env="test",
        database_url="sqlite:///./test.db",
        openaq_api_key=secret_key,
        ingestion_max_retries=1,
        ingestion_retry_backoff_seconds=0.05,
        bronze_data_dir=str(tmp_path / "bronze"),
    )
    orchestrator = IngestionOrchestrator(
        settings=settings,
        openaq_client=OpenAQClient(settings=settings, http_client=_mock_http_client(failing_openaq)),
        weather_client=OpenMeteoWeatherClient(
            settings=settings,
            http_client=_mock_http_client(weather_handler),
        ),
        air_quality_client=OpenMeteoAirQualityClient(
            settings=settings,
            http_client=_mock_http_client(aq_handler),
        ),
        sleep_fn=lambda _s: None,
    )

    cycle = orchestrator.run_cycle()
    assert len(get_all_zones()) == 10
    assert cycle.status == IngestionTaskStatus.PARTIAL_SUCCESS

    # OpenAQ failed without stopping Open-Meteo providers
    assert cycle.sources["openaq"].status == IngestionTaskStatus.FAILED
    assert cycle.sources["openaq"].zones_failed == 10

    # Weather had 1 zone fail and 9 zones succeed
    weather_summary = cycle.sources["openmeteo_weather"]
    assert weather_summary.status == IngestionTaskStatus.PARTIAL_SUCCESS
    assert weather_summary.zones_succeeded == 9
    assert weather_summary.zones_failed == 1
    assert weather_summary.total_records_written == 9 * 6

    # Air quality succeeded across all 10 zones
    aq_summary = cycle.sources["openmeteo_air_quality"]
    assert aq_summary.status == IngestionTaskStatus.SUCCESS
    assert aq_summary.zones_succeeded == 10
    assert aq_summary.total_records_written == 10 * 8

    # Secret must never appear in logs or error summaries
    assert secret_key not in caplog.text
    if cycle.sources["openaq"].error is not None:
        assert secret_key not in cycle.sources["openaq"].error.message


def test_failed_bronze_write_isolates_zone_and_does_not_advance_watermark(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify OSError during Bronze write does not abort other zones or advance watermarks."""
    def weather_handler(request: httpx.Request) -> httpx.Response:
        lat = float(request.url.params["latitude"])
        lon = float(request.url.params["longitude"])
        return httpx.Response(200, json=_make_weather_payload(lat, lon))

    storage = BronzeStorage(base_dir=tmp_path / "bronze")
    original_write = storage.write_raw_batch

    def flaky_write(**kwargs):
        if kwargs["zone_id"] == "hebbal":
            raise OSError("Simulated disk write failure")
        return original_write(**kwargs)

    monkeypatch.setattr(storage, "write_raw_batch", flaky_write)

    settings = Settings(
        app_name="AirPulse",
        app_env="test",
        database_url="sqlite:///./test.db",
        ingestion_max_retries=0,
        bronze_data_dir=str(tmp_path / "bronze"),
    )
    orchestrator = IngestionOrchestrator(
        settings=settings,
        weather_client=OpenMeteoWeatherClient(
            settings=settings,
            http_client=_mock_http_client(weather_handler),
        ),
        bronze_storage=storage,
        sleep_fn=lambda _s: None,
    )

    hebbal = get_zone_by_id("hebbal")
    central = get_zone_by_id("central_bengaluru")
    summary = orchestrator.ingest_openmeteo_weather(zones=[hebbal, central], run_id="disk-err")
    assert summary.status == IngestionTaskStatus.PARTIAL_SUCCESS
    assert summary.zones_failed == 1
    assert summary.zones_succeeded == 1
    assert summary.zone_summaries[0].status == IngestionTaskStatus.FAILED
    assert summary.zone_summaries[0].records_written == 0
    assert summary.zone_summaries[0].error is not None
    assert summary.zone_summaries[0].error.error_type == "storage_error"
    assert summary.zone_summaries[1].status == IngestionTaskStatus.SUCCESS


def test_descending_truncated_openaq_response_holds_watermark(tmp_path: Path) -> None:
    """Verify non-ascending truncated pagination does not skip older observations."""
    base_time = datetime(2026, 12, 9, 0, 0, tzinfo=timezone.utc)
    # 1000 records ordered newest-first (descending) across 10 pages
    all_desc_items = [
        {
            "value": 20.0 + (idx % 10),
            "parameter": {"id": 2, "name": "pm25", "units": "µg/m³"},
            "period": {
                "datetimeFrom": {
                    "utc": (base_time + timedelta(minutes=1000 - idx)).strftime("%Y-%m-%dT%H:%M:%SZ")
                },
                "datetimeTo": {
                    "utc": (base_time + timedelta(minutes=1001 - idx)).strftime("%Y-%m-%dT%H:%M:%SZ")
                },
            },
        }
        for idx in range(1000)
    ]

    def openaq_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v3/locations":
            return httpx.Response(
                200,
                json={
                    "meta": {"page": 1, "limit": 100, "found": 1},
                    "results": [
                        {
                            "id": 9901,
                            "name": "Mock Central Station",
                            "coordinates": {"latitude": 12.9716, "longitude": 77.5946},
                            "sensors": [
                                {
                                    "id": 5001,
                                    "name": "pm25",
                                    "parameter": {"id": 2, "name": "pm25", "units": "µg/m³"},
                                }
                            ],
                        }
                    ],
                },
            )
        if request.url.path == "/v3/sensors/5001/measurements":
            page = int(request.url.params["page"])
            limit = int(request.url.params["limit"])
            start = (page - 1) * limit
            chunk = all_desc_items[start : start + limit]
            return httpx.Response(
                200,
                json={"meta": {"page": page, "limit": limit, "found": 1500}, "results": chunk},
            )
        return httpx.Response(404)

    storage = BronzeStorage(base_dir=tmp_path / "bronze")
    settings = Settings(
        app_name="AirPulse",
        app_env="test",
        database_url="sqlite:///./test.db",
        openaq_api_key="mock-key",
        ingestion_max_retries=0,
        bronze_data_dir=str(tmp_path / "bronze"),
    )
    orchestrator = IngestionOrchestrator(
        settings=settings,
        openaq_client=OpenAQClient(settings=settings, http_client=_mock_http_client(openaq_handler)),
        bronze_storage=storage,
        sleep_fn=lambda _s: None,
    )

    central = get_zone_by_id("central_bengaluru")
    summary = orchestrator.ingest_openaq(zones=[central], run_id="trunc-desc")
    assert summary.total_records_written == 1000
    assert any("truncated" in msg for msg in summary.zone_summaries[0].limitations)
    assert storage.get_sensor_watermark(5001) is None
