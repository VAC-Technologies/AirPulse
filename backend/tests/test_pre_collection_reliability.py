"""Automated tests for Workstream A & B reliability improvements."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys
import threading

import httpx
import pytest
from sqlalchemy import text

from backend.app.common.locks import CrossProcessLock, ProcessLockError
from backend.app.config import Settings
from backend.app.config.zones import get_zone_by_id
from backend.app.database.connection import create_db_engine, normalize_database_url
from backend.app.database.models import init_db
from backend.app.ingestion.bronze_storage import BronzeStorage, read_bronze_json
from backend.app.ingestion.http_client import create_http_client, parse_retry_after_seconds
from backend.app.ingestion.openaq_client import OpenAQClient
from backend.app.ingestion.openmeteo_air_quality_client import OpenMeteoAirQualityClient
from backend.app.ingestion.openmeteo_weather_client import OpenMeteoWeatherClient
from backend.app.ingestion.orchestrator import IngestionOrchestrator
from backend.app.ingestion.retry import RetryPolicy, execute_with_retry
from backend.app.ingestion.scheduler import resolve_schedule_interval_seconds
from backend.app.ingestion.schemas import APIErrorInfo, IngestionTaskStatus
from backend.app.medallion.bronze_reader import read_bronze_batches


def _mock_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _multi_zone_openaq_handler(call_counter: dict[str, int], windows_seen: list[tuple[str, str]]):
    # Central Bengaluru (12.9716, 77.5946) and Rajajinagar (12.9982, 77.5530) are ~5.4 km apart.
    # Station at (12.9850, 77.5750) sits < 3 km from both zones and ~4.3 km from Vijayanagar.
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v3/locations":
            return httpx.Response(
                200,
                json={
                    "meta": {"page": 1, "limit": 100, "found": 1},
                    "results": [
                        {
                            "id": 8801,
                            "name": "Mock Shared Central Station",
                            "coordinates": {"latitude": 12.9850, "longitude": 77.5750},
                            "sensors": [
                                {
                                    "id": 7701,
                                    "name": "pm25",
                                    "parameter": {"id": 2, "name": "pm25", "units": "µg/m³"},
                                }
                            ],
                        }
                    ],
                },
            )
        if request.url.path == "/v3/sensors/7701/measurements":
            call_counter["sensor_7701"] += 1
            windows_seen.append(
                (request.url.params["datetime_from"], request.url.params["datetime_to"])
            )
            results = [
                {
                    "value": 42.0,
                    "parameter": {"id": 2, "name": "pm25", "units": "µg/m³"},
                    "period": {
                        "datetimeFrom": {"utc": "2026-12-09T09:00:00Z"},
                        "datetimeTo": {"utc": "2026-12-09T10:00:00Z"},
                    },
                },
                {
                    "value": 45.5,
                    "parameter": {"id": 2, "name": "pm25", "units": "µg/m³"},
                    "period": {
                        "datetimeFrom": {"utc": "2026-12-09T10:00:00Z"},
                        "datetimeTo": {"utc": "2026-12-09T11:00:00Z"},
                    },
                },
            ]
            return httpx.Response(
                200,
                json={"meta": {"page": 1, "limit": 100, "found": len(results)}, "results": results},
            )
        return httpx.Response(404)

    return handler


def test_shared_sensor_cached_once_and_projected_to_all_matching_zones(tmp_path: Path) -> None:
    """Shared sensor must be fetched once per cycle and projected evenly to all nearby zones."""
    call_counter = {"sensor_7701": 0}
    windows_seen: list[tuple[str, str]] = []
    handler = _multi_zone_openaq_handler(call_counter, windows_seen)

    now_fixed = datetime(2026, 12, 9, 11, 15, tzinfo=timezone.utc)
    settings = Settings(
        app_name="AirPulse",
        app_env="test",
        database_url="sqlite:///./test.db",
        openaq_api_key="mock-key",
        ingestion_max_retries=0,
        openaq_request_pace_seconds=0.0,
        bronze_data_dir=str(tmp_path / "bronze"),
        openaq_coverage_radius_km=10.0,
    )
    storage = BronzeStorage(base_dir=tmp_path / "bronze")
    orchestrator = IngestionOrchestrator(
        settings=settings,
        openaq_client=OpenAQClient(settings=settings, http_client=_mock_client(handler)),
        bronze_storage=storage,
        sleep_fn=lambda _s: None,
        clock_fn=lambda: now_fixed,
    )

    zones = [get_zone_by_id("hebbal"), get_zone_by_id("rajajinagar"), get_zone_by_id("central_bengaluru")]
    summary = orchestrator.ingest_openaq(zones=zones, run_id="shared-1")

    assert summary.status == IngestionTaskStatus.SUCCESS
    assert call_counter["sensor_7701"] == 1
    assert summary.unique_sensors_fetched == 1
    assert summary.sensor_cache_hits == 2
    assert len(windows_seen) == 1
    for z_sum in summary.zone_summaries:
        assert z_sum.status == IngestionTaskStatus.SUCCESS
        assert z_sum.records_fetched == 2
        assert z_sum.records_written == 2
        assert storage.get_sensor_watermark(7701, zone_id=z_sum.zone_id) == datetime(
            2026, 12, 9, 11, 0, tzinfo=timezone.utc
        )

    # Second cycle shares earliest watermark (11:00Z - 60m = 10:00Z) across all 3 zones
    second_summary = orchestrator.ingest_openaq(zones=zones, run_id="shared-2")
    assert call_counter["sensor_7701"] == 2
    assert windows_seen[1][0] == "2026-12-09T10:00:00Z"
    assert second_summary.total_records_written == 0
    assert second_summary.total_duplicates_skipped == 6

    # Existing Bronze reader reads all projected envelopes cleanly
    read_res = read_bronze_batches(tmp_path / "bronze")
    assert len(read_res.envelopes) == 3
    assert read_res.failed_files == []


def test_partial_zone_projection_failure_holds_watermark_and_recovers_idempotently(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """If Bronze write fails for one matching zone, watermark holds so next cycle recovers it."""
    call_counter = {"sensor_7701": 0}
    windows_seen: list[tuple[str, str]] = []
    handler = _multi_zone_openaq_handler(call_counter, windows_seen)

    storage = BronzeStorage(base_dir=tmp_path / "bronze")
    original_write = storage.write_raw_batch
    fail_central = {"enabled": True}

    def flaky_write(**kwargs):
        if fail_central["enabled"] and kwargs["zone_id"] == "central_bengaluru":
            raise OSError("Simulated write error")
        return original_write(**kwargs)

    monkeypatch.setattr(storage, "write_raw_batch", flaky_write)

    now_fixed = datetime(2026, 12, 9, 11, 15, tzinfo=timezone.utc)
    settings = Settings(
        app_name="AirPulse",
        app_env="test",
        database_url="sqlite:///./test.db",
        openaq_api_key="mock-key",
        ingestion_max_retries=0,
        openaq_request_pace_seconds=0.0,
        bronze_data_dir=str(tmp_path / "bronze"),
        openaq_coverage_radius_km=10.0,
    )
    orchestrator = IngestionOrchestrator(
        settings=settings,
        openaq_client=OpenAQClient(settings=settings, http_client=_mock_client(handler)),
        bronze_storage=storage,
        sleep_fn=lambda _s: None,
        clock_fn=lambda: now_fixed,
    )

    zones = [get_zone_by_id("rajajinagar"), get_zone_by_id("central_bengaluru")]
    first = orchestrator.ingest_openaq(zones=zones, run_id="part-1")
    assert first.status == IngestionTaskStatus.PARTIAL_SUCCESS
    assert first.zones_succeeded == 1
    assert first.zones_failed == 1
    # Watermark MUST stay None until all intended zones succeed
    assert storage.get_shared_sensor_watermark(7701, ["rajajinagar", "central_bengaluru"]) is None

    # Recover next cycle: Rajajinagar skips already-written keys; Central Bengaluru receives both rows
    fail_central["enabled"] = False
    second = orchestrator.ingest_openaq(zones=zones, run_id="part-2")
    assert second.status == IngestionTaskStatus.SUCCESS
    raj_sum, central_sum = second.zone_summaries
    assert raj_sum.duplicates_skipped == 2
    assert raj_sum.records_written == 0
    assert central_sum.records_written == 2
    assert storage.get_shared_sensor_watermark(7701, ["rajajinagar", "central_bengaluru"]) == datetime(
        2026, 12, 9, 11, 0, tzinfo=timezone.utc
    )


def test_legacy_state_fallback_and_new_sensor_recovery(tmp_path: Path) -> None:
    """Verify legacy global sensor_watermarks remain compatible and unseen sensors start clean."""
    state_dir = tmp_path / "bronze" / "_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    # Legacy M2 state without zone_sensor_watermarks or forecast_payload_hashes
    (state_dir / "ingestion_state.json").write_text(
        json.dumps(
            {
                "sensor_watermarks": {"7701": "2026-12-09T10:00:00Z"},
                "seen_dedup_keys": [],
            }
        ),
        encoding="utf-8",
    )
    storage = BronzeStorage(base_dir=tmp_path / "bronze")
    assert storage.get_sensor_watermark(7701) == datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)
    assert storage.get_shared_sensor_watermark(7701, ["rajajinagar"]) == datetime(
        2026, 12, 9, 10, 0, tzinfo=timezone.utc
    )
    assert storage.get_shared_sensor_watermark(99999, ["rajajinagar"]) is None


def test_http_client_pooling_and_tls_strictness(monkeypatch) -> None:
    """Verify session() reuses a single httpx.Client cleanly with verify=True preserved."""
    created_clients: list[httpx.Client] = []

    class _TrackingClient(httpx.Client):
        def __init__(self, *args, **kwargs):
            assert kwargs.get("verify", True) is True
            super().__init__(*args, **kwargs)
            self.requests_seen = 0
            self.was_closed = False
            created_clients.append(self)

        def get(self, url, **kwargs):
            self.requests_seen += 1
            req = httpx.Request("GET", str(url))
            return httpx.Response(
                200,
                request=req,
                json={"meta": {"found": 0}, "results": [], "hourly": {"time": []}},
            )

        def close(self):
            self.was_closed = True
            super().close()

    monkeypatch.setattr(httpx, "Client", _TrackingClient)

    settings = Settings(app_name="AirPulse", app_env="test", database_url="sqlite:///:memory:", openaq_api_key="k")
    client = OpenAQClient(settings=settings)
    with client.session():
        client.find_locations((77.0, 12.0, 78.0, 13.0))
        client.get_sensor_measurements(123, "2026-12-09T00:00:00Z", "2026-12-09T01:00:00Z")

    assert len(created_clients) == 1
    assert created_clients[0].requests_seen == 2
    assert created_clients[0].was_closed is True

    # TLS verify=True must remain enabled in create_http_client
    real_client = create_http_client(2.0, 5.0)
    try:
        assert real_client._transport is not None
    finally:
        real_client.close()


def test_retry_after_429_bounded_backoff_and_deterministic_jitter() -> None:
    """Verify HTTP 429 honors Retry-After, jitter, max_delay cap, and skips non-retryable 400."""
    now_ref = datetime(2026, 12, 9, 12, 0, 0, tzinfo=timezone.utc)
    assert parse_retry_after_seconds({"Retry-After": "12"}) == 12.0
    assert parse_retry_after_seconds({"Retry-After": "Wed, 09 Dec 2026 12:00:15 GMT"}, now=now_ref) == 15.0
    assert parse_retry_after_seconds({"Retry-After": "invalid"}) is None

    delays: list[float] = []
    stats: dict[str, int] = {}
    calls = {"n": 0}

    def op_429():
        calls["n"] += 1
        if calls["n"] == 1:
            return None, APIErrorInfo(
                error_type="http_error",
                message="429",
                status_code=429,
                retry_after_seconds=9.0,
            )
        if calls["n"] == 2:
            return None, APIErrorInfo(
                error_type="http_error",
                message="429",
                status_code=429,
                retry_after_seconds=120.0,  # exceeds cap 30.0
            )
        return "ok", None

    res, attempts = execute_with_retry(
        op_429,
        policy=RetryPolicy(
            max_retries=3,
            base_delay_seconds=1.0,
            max_delay_seconds=30.0,
            jitter_ratio=0.5,
        ),
        extract_error=lambda item: item[1],
        sleep_fn=delays.append,
        jitter_fn=lambda lo, hi: hi,  # deterministic upper bound
        stats_out=stats,
    )
    assert res == ("ok", None)
    assert attempts == 3
    assert delays == [9.0, 30.0]
    assert stats == {"http_429_count": 2, "retry_count": 2}

    # Verify deterministic jitter math without Retry-After
    jitter_policy = RetryPolicy(max_retries=2, base_delay_seconds=2.0, max_delay_seconds=10.0, jitter_ratio=0.25)
    assert jitter_policy.delay_for_attempt(0, jitter_fn=lambda lo, _hi: lo) == 1.5
    assert jitter_policy.delay_for_attempt(0, jitter_fn=lambda _lo, hi: hi) == 2.5

    # Permanent 400 / 404 must not retry
    perm_calls = {"n": 0}
    perm_stats: dict[str, int] = {}
    _, perm_attempts = execute_with_retry(
        lambda: (perm_calls.__setitem__("n", perm_calls["n"] + 1) or (None, APIErrorInfo(error_type="http_error", message="400", status_code=400))),
        policy=RetryPolicy(max_retries=3),
        extract_error=lambda item: item[1],
        sleep_fn=lambda _s: None,
        stats_out=perm_stats,
    )
    assert perm_attempts == 1
    assert perm_stats == {"http_error_count": 1}


def test_openmeteo_payload_hash_deduplication_and_revision_persistence(tmp_path: Path) -> None:
    """Identical Open-Meteo payloads skip duplicate Bronze files across restarts; updates persist."""
    weather_values = {"temp": 26.0, "gen_ms": 0.11}

    def weather_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "latitude": float(request.url.params["latitude"]),
                "longitude": float(request.url.params["longitude"]),
                "generationtime_ms": weather_values["gen_ms"],
                "timezone": "Asia/Kolkata",
                "hourly_units": {"temperature_2m": "°C"},
                "hourly": {"time": ["2026-12-09T10:00"], "temperature_2m": [weather_values["temp"]]},
            },
        )

    hebbal = [get_zone_by_id("hebbal")]
    settings = Settings(
        app_name="AirPulse",
        app_env="test",
        database_url="sqlite:///./test.db",
        ingestion_max_retries=0,
        bronze_data_dir=str(tmp_path / "bronze"),
    )

    orch1 = IngestionOrchestrator(
        settings=settings,
        weather_client=OpenMeteoWeatherClient(settings=settings, http_client=_mock_client(weather_handler)),
        sleep_fn=lambda _s: None,
    )
    s1 = orch1.ingest_openmeteo_weather(zones=hebbal, run_id="om-1")
    assert s1.total_records_written == 6

    # Simulated process restart with changed volatile generationtime_ms only -> MUST skip write
    weather_values["gen_ms"] = 0.89
    orch2 = IngestionOrchestrator(
        settings=settings,
        weather_client=OpenMeteoWeatherClient(settings=settings, http_client=_mock_client(weather_handler)),
        sleep_fn=lambda _s: None,
    )
    s2 = orch2.ingest_openmeteo_weather(zones=hebbal, run_id="om-2")
    assert s2.status == IngestionTaskStatus.SUCCESS
    assert s2.total_records_written == 0
    assert s2.total_duplicates_skipped == 6

    # Genuine forecast revision -> MUST write a new Bronze batch
    weather_values["temp"] = 27.2
    s3 = orch2.ingest_openmeteo_weather(zones=hebbal, run_id="om-3")
    assert s3.total_records_written == 6
    assert len(read_bronze_batches(tmp_path / "bronze").envelopes) == 2


def test_separate_provider_intervals_and_graceful_shutdown(tmp_path: Path) -> None:
    """Verify provider schedule defaults and graceful stop_event shutdown between sensors."""
    s = Settings(app_name="AirPulse", app_env="test", database_url="sqlite:///:memory:")
    assert resolve_schedule_interval_seconds(["openaq"], s) == 1800.0
    assert resolve_schedule_interval_seconds(["openmeteo_weather"], s) == 3600.0
    assert resolve_schedule_interval_seconds(["openmeteo_air_quality"], s) == 3600.0
    assert resolve_schedule_interval_seconds(["openaq", "openmeteo_weather"], s) == 900.0
    assert resolve_schedule_interval_seconds(["openaq"], s, override_minutes=5) == 300.0

    stop_event = threading.Event()
    calls = {"sensors_hit": 0}

    def shutdown_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v3/locations":
            return httpx.Response(
                200,
                json={
                    "meta": {"found": 1},
                    "results": [
                        {
                            "id": 9901,
                            "name": "Mock Station",
                            "coordinates": {"latitude": 12.9716, "longitude": 77.5946},
                            "sensors": [
                                {"id": 101, "name": "pm25", "parameter": {"id": 2, "name": "pm25", "units": "µg/m³"}},
                                {"id": 102, "name": "pm10", "parameter": {"id": 1, "name": "pm10", "units": "µg/m³"}},
                            ],
                        }
                    ],
                },
            )
        calls["sensors_hit"] += 1
        stop_event.set()  # Trigger shutdown right after first sensor
        return httpx.Response(200, json={"meta": {"found": 0}, "results": []})

    orch_settings = Settings(
        app_name="AirPulse",
        app_env="test",
        database_url="sqlite:///:memory:",
        openaq_api_key="k",
        ingestion_max_retries=0,
        openaq_request_pace_seconds=0.0,
        bronze_data_dir=str(tmp_path / "bronze"),
    )
    orch = IngestionOrchestrator(
        settings=orch_settings,
        openaq_client=OpenAQClient(settings=orch_settings, http_client=_mock_client(shutdown_handler)),
        sleep_fn=lambda _s: None,
    )
    res = orch.ingest_openaq(zones=[get_zone_by_id("central_bengaluru")], run_id="stop-1", stop_event=stop_event)
    assert calls["sensors_hit"] == 1
    assert any("interrupted early" in msg for msg in res.zone_summaries[0].limitations)


def test_cross_process_lock_blocks_active_and_recovers_on_crash(tmp_path: Path, monkeypatch) -> None:
    """Verify persistent lock files, two-process contention, release, crash recovery, and failure cleanup."""
    lock_file = tmp_path / "locks" / "pipeline.lock"

    # 1. Stale metadata on an unheld lock file must NOT block acquisition
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    lock_file.write_text(json.dumps({"pid": 999999, "operation": "dead_pid"}), encoding="utf-8")

    # 2. Spawn process A acquiring lock cleanly, then test active contention from process B
    holder_code = (
        "import sys, time; "
        "from backend.app.common.locks import CrossProcessLock; "
        "lock = CrossProcessLock(sys.argv[1], operation='sub_holder').acquire(); "
        "print('READY', flush=True); "
        "time.sleep(float(sys.argv[2])); "
        "lock.release()"
    )
    proc_a = subprocess.Popen(
        [sys.executable, "-c", holder_code, str(lock_file), "0.8"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        ready = proc_a.stdout.readline().strip() if proc_a.stdout else ""
        assert ready == "READY"

        # Two independent processes cannot hold the same lock simultaneously (timeout respected)
        with pytest.raises(ProcessLockError):
            CrossProcessLock(lock_file, operation="contender", timeout_seconds=0.05, poll_interval_seconds=0.02).acquire()
        assert lock_file.exists()

        # Wait for process A to finish & release normally -> lock file remains persistent on disk
        assert proc_a.wait(timeout=5) == 0
        assert lock_file.exists()

        # Second process / contender acquires cleanly after first releases
        contender_code = "\n".join(
            [
                "import sys",
                "from backend.app.common.locks import CrossProcessLock",
                "with CrossProcessLock(sys.argv[1], operation='second_proc', timeout_seconds=0.5) as lk:",
                "    assert lk.is_acquired",
            ]
        )
        proc_b = subprocess.run([sys.executable, "-c", contender_code, str(lock_file)], capture_output=True, text=True)
        assert proc_b.returncode == 0
        assert lock_file.exists()
    finally:
        if proc_a.poll() is None:
            proc_a.kill()
            proc_a.wait(timeout=5)

    # 3. Terminated process does not leave an unrecoverable OS lock
    crash_proc = subprocess.Popen(
        [sys.executable, "-c", holder_code, str(lock_file), "30"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        ready2 = crash_proc.stdout.readline().strip() if crash_proc.stdout else ""
        assert ready2 == "READY"
        crash_proc.kill()
        crash_proc.wait(timeout=5)
    finally:
        if crash_proc.poll() is None:
            crash_proc.kill()
            crash_proc.wait(timeout=5)

    with CrossProcessLock(lock_file, operation="recovered", timeout_seconds=0.5) as recovered:
        assert recovered.is_acquired
        # Repeated acquire/release on same instance stays safe
        assert recovered.acquire() is recovered
        meta = json.loads(lock_file.read_text(encoding="utf-8"))
        assert meta["operation"] == "recovered"
    # Lock file MUST remain persistent after release, and repeated release() is a safe no-op
    assert lock_file.exists()
    recovered.release()

    # 4. Metadata-write failure after OS lock acquisition must release OS lock & close FD
    import os as _os

    def _boom_write(_fd, _data):
        raise OSError("Simulated disk full while writing lock metadata")

    monkeypatch.setattr(_os, "write", _boom_write)
    with pytest.raises(OSError, match="Simulated disk full"):
        CrossProcessLock(lock_file, operation="broken_meta").acquire()
    monkeypatch.undo()

    # Subsequent acquire MUST succeed cleanly (no leaked lock or descriptor)
    with CrossProcessLock(lock_file, operation="post_meta_failure", timeout_seconds=0.2) as clean_lock:
        assert clean_lock.is_acquired
    assert lock_file.exists()


def test_scheduled_cli_holds_provider_lock_across_cycles_and_releases_on_exit_or_error(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify CLI --schedule holds provider lock across all cycles and releases on exit or crash."""
    import scripts.run_ingestion as run_cli

    lock_dir = tmp_path / "locks"
    fake_settings = Settings(
        app_name="AirPulse",
        app_env="test",
        database_url="sqlite:///:memory:",
        bronze_data_dir=str(tmp_path / "bronze"),
        process_lock_dir=str(lock_dir),
    )

    observed_during_cycles: list[bool] = []

    class _LockInspectingOrchestrator:
        def __init__(self, *, settings=None) -> None:
            self.cycles = 0

        def run_cycle(self, *, sources=None, zones=None, stop_event=None):
            self.cycles += 1
            # During both cycle 1 and cycle 2, the provider lock MUST still be actively held
            lock_path = lock_dir / "ingestion_openaq.lock"
            with pytest.raises(ProcessLockError):
                CrossProcessLock(lock_path, operation="probe", timeout_seconds=0.0).acquire()
            observed_during_cycles.append(True)
            now = datetime.now(timezone.utc)
            from backend.app.ingestion.schemas import IngestionCycleSummary
            return IngestionCycleSummary(
                run_id=f"c-{self.cycles}",
                started_at=now,
                completed_at=now,
                duration_seconds=0.01,
                status=IngestionTaskStatus.SUCCESS,
                sources={},
            )

    monkeypatch.setattr(run_cli, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(run_cli, "IngestionOrchestrator", _LockInspectingOrchestrator)
    monkeypatch.setattr(run_cli, "resolve_schedule_interval_seconds", lambda *_a, **_kw: 0.05)

    exit_code = run_cli.main(
        ["--source", "openaq", "--zone", "hebbal", "--schedule", "--interval-minutes", "1", "--max-cycles", "2"]
    )
    assert exit_code == 0
    assert observed_during_cycles == [True, True]
    lock_file = lock_dir / "ingestion_openaq.lock"
    assert lock_file.exists()
    with CrossProcessLock(lock_file, operation="after_normal_exit", timeout_seconds=0.1) as lk:
        assert lk.is_acquired

    # Verify lock releases cleanly if scheduler raises unexpectedly
    class _CrashingScheduler:
        def __init__(self, **_kwargs) -> None:
            pass

        def run_forever(self, **_kwargs) -> None:
            raise RuntimeError("Simulated scheduler fatal error")

    monkeypatch.setattr(run_cli, "IngestionScheduler", _CrashingScheduler)
    with pytest.raises(RuntimeError, match="Simulated scheduler fatal error"):
        run_cli.main(["--source", "openaq", "--zone", "hebbal", "--schedule", "--max-cycles", "1"])

    with CrossProcessLock(lock_file, operation="after_exception", timeout_seconds=0.1) as lk2:
        assert lk2.is_acquired


def test_sqlite_wal_busy_timeout_and_postgres_compatibility(tmp_path: Path) -> None:
    """Verify file-backed SQLite sets WAL + busy_timeout while PostgreSQL URLs remain compatible."""
    db_path = tmp_path / "wal_check.db"
    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    init_db(engine)
    with engine.connect() as conn:
        busy = conn.execute(text("PRAGMA busy_timeout")).scalar()
        mode = conn.execute(text("PRAGMA journal_mode")).scalar()
        assert int(busy) >= 10000
        assert str(mode).lower() == "wal"
    engine.dispose()

    assert normalize_database_url("postgresql://u:p@host:5432/db") == "postgresql+psycopg://u:p@host:5432/db"


def test_single_zone_sensor_and_missing_station_handling(tmp_path: Path) -> None:
    """Verify single-zone sensors fetch with zero cache hits while distant zones are marked partial."""
    call_counter = {"sensor_7701": 0}
    windows_seen: list[tuple[str, str]] = []
    handler = _multi_zone_openaq_handler(call_counter, windows_seen)

    settings = Settings(
        app_name="AirPulse",
        app_env="test",
        database_url="sqlite:///:memory:",
        openaq_api_key="mock-key",
        ingestion_max_retries=0,
        openaq_request_pace_seconds=0.0,
        bronze_data_dir=str(tmp_path / "bronze"),
        openaq_coverage_radius_km=5.0,
    )
    orch = IngestionOrchestrator(
        settings=settings,
        openaq_client=OpenAQClient(settings=settings, http_client=_mock_client(handler)),
        sleep_fn=lambda _s: None,
    )

    # Rajajinagar is within 5 km of mock station; Electronic City is far away
    summary = orch.ingest_openaq(
        zones=[get_zone_by_id("rajajinagar"), get_zone_by_id("electronic_city")],
        run_id="single-1",
    )
    assert summary.status == IngestionTaskStatus.PARTIAL_SUCCESS
    assert summary.unique_sensors_fetched == 1
    assert summary.sensor_cache_hits == 0
    assert call_counter["sensor_7701"] == 1
    assert summary.zone_summaries[0].status == IngestionTaskStatus.SUCCESS
    assert summary.zone_summaries[1].status == IngestionTaskStatus.PARTIAL_SUCCESS


def test_empty_openaq_sensor_response_skips_filter_new_records_and_keeps_watermark(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Empty OpenAQ sensor responses must not call filter_new_records or alter watermarks."""
    existing_wm = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)
    storage = BronzeStorage(base_dir=tmp_path / "bronze")
    storage.commit_sensor_progress(
        sensor_id=7701,
        latest_timestamp=existing_wm,
        new_dedup_keys=["existing-key-1"],
        zone_ids=["rajajinagar", "central_bengaluru"],
    )

    filter_calls = {"count": 0}
    original_filter = storage.filter_new_records

    def spy_filter(records):
        filter_calls["count"] += 1
        return original_filter(records)

    monkeypatch.setattr(storage, "filter_new_records", spy_filter)

    def mixed_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v3/locations":
            return httpx.Response(
                200,
                json={
                    "meta": {"found": 1},
                    "results": [
                        {
                            "id": 8801,
                            "name": "Mock Shared Station",
                            "coordinates": {"latitude": 12.9850, "longitude": 77.5750},
                            "sensors": [
                                {"id": 7701, "name": "pm25", "parameter": {"id": 2, "name": "pm25", "units": "µg/m³"}},
                                {"id": 7702, "name": "pm10", "parameter": {"id": 1, "name": "pm10", "units": "µg/m³"}},
                            ],
                        }
                    ],
                },
            )
        if request.url.path == "/v3/sensors/7701/measurements":
            # Empty response for sensor 7701 (which has existing watermark 10:00Z)
            return httpx.Response(200, json={"meta": {"found": 0}, "results": []})
        if request.url.path == "/v3/sensors/7702/measurements":
            # Empty response for previously unseen sensor 7702
            return httpx.Response(200, json={"meta": {"found": 0}, "results": []})
        return httpx.Response(404)

    settings = Settings(
        app_name="AirPulse",
        app_env="test",
        database_url="sqlite:///:memory:",
        openaq_api_key="mock-key",
        ingestion_max_retries=0,
        openaq_request_pace_seconds=0.0,
        bronze_data_dir=str(tmp_path / "bronze"),
        openaq_coverage_radius_km=10.0,
    )
    orch = IngestionOrchestrator(
        settings=settings,
        openaq_client=OpenAQClient(settings=settings, http_client=_mock_client(mixed_handler)),
        bronze_storage=storage,
        sleep_fn=lambda _s: None,
    )

    zones = [get_zone_by_id("rajajinagar"), get_zone_by_id("central_bengaluru")]
    state_file = tmp_path / "bronze" / "_state" / "ingestion_state.json"
    state_before = state_file.read_bytes()

    # Track lock acquisitions: only pre-loop get_shared_sensor_watermark should inspect state (2 sensors = 2 locks, 0 inside projection loop)
    lock_acquires = {"count": 0}
    orig_cross_lock = storage._state_cross_lock

    def spy_cross_lock():
        lock_acquires["count"] += 1
        return orig_cross_lock()

    monkeypatch.setattr(storage, "_state_cross_lock", spy_cross_lock)

    summary = orch.ingest_openaq(zones=zones, run_id="empty-1")

    assert summary.status == IngestionTaskStatus.SUCCESS
    assert summary.total_records_fetched == 0
    assert summary.total_records_written == 0
    assert filter_calls["count"] == 0
    assert lock_acquires["count"] == 2  # once per unique sensor window check only; 0 during empty projection loop
    assert state_file.read_bytes() == state_before
    monkeypatch.undo()
    assert storage.get_shared_sensor_watermark(7701, ["rajajinagar", "central_bengaluru"]) == existing_wm
    assert storage.get_shared_sensor_watermark(7702, ["rajajinagar", "central_bengaluru"]) is None
    assert not (tmp_path / "bronze" / "openaq").exists()
