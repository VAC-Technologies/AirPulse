"""Automated tests for M2 scheduler configuration, overlap guard, shutdown, and CLI."""

from datetime import datetime, timezone
import io
import logging
import threading
import time

import pytest

from backend.app.config import Settings, get_settings
from backend.app.ingestion.scheduler import (
    IngestionScheduler,
    get_scheduler,
    reset_scheduler_instance,
)
from backend.app.ingestion.schemas import IngestionCycleSummary, IngestionTaskStatus
from scripts.run_ingestion import build_parser, configure_cli_logging, main as cli_main


class _FakeOrchestrator:
    def __init__(self, delay_seconds: float = 0.0) -> None:
        self.delay_seconds = delay_seconds
        self.calls: list[tuple[tuple[str, ...] | None, tuple[str, ...] | None]] = []
        self.started_event = threading.Event()
        self.release_event = threading.Event()

    def run_cycle(self, *, sources=None, zones=None) -> IngestionCycleSummary:
        src_tuple = tuple(sources) if sources is not None else None
        zone_tuple = tuple(z.zone_id for z in zones) if zones is not None else None
        self.calls.append((src_tuple, zone_tuple))
        self.started_event.set()
        if self.delay_seconds > 0:
            self.release_event.wait(timeout=self.delay_seconds)
        now = datetime.now(timezone.utc)
        return IngestionCycleSummary(
            run_id=f"fake-run-{len(self.calls)}",
            started_at=now,
            completed_at=now,
            duration_seconds=0.01,
            status=IngestionTaskStatus.SUCCESS,
            sources={},
        )


def test_scheduler_interval_config_and_singleton(monkeypatch) -> None:
    """Verify default 15-minute interval, env override, and singleton behavior."""
    reset_scheduler_instance()
    get_settings.cache_clear()
    try:
        monkeypatch.delenv("INGESTION_INTERVAL_MINUTES", raising=False)
        default_settings = get_settings()
        assert default_settings.ingestion_interval_minutes == 15

        default_sched = IngestionScheduler(settings=default_settings)
        assert default_sched.interval_seconds == 900.0

        monkeypatch.setenv("INGESTION_INTERVAL_MINUTES", "20")
        get_settings.cache_clear()
        custom_settings = get_settings()
        assert custom_settings.ingestion_interval_minutes == 20

        s1 = get_scheduler(settings=custom_settings)
        s2 = get_scheduler(settings=custom_settings)
        assert s1 is s2
        assert s1.interval_seconds == 1200.0
        assert not s1.is_running
    finally:
        reset_scheduler_instance()
        get_settings.cache_clear()


def test_importing_fastapi_app_does_not_start_scheduler() -> None:
    """Verify importing backend.app.main leaves scheduler unstarted."""
    reset_scheduler_instance()
    import backend.app.main  # noqa: F401

    scheduler = get_scheduler()
    assert not scheduler.is_running
    assert not scheduler.is_job_active
    reset_scheduler_instance()


def test_scheduler_prevents_overlapping_jobs_and_stops_gracefully() -> None:
    """Verify concurrent run_once skips overlap and start/stop exits cleanly."""
    fake = _FakeOrchestrator(delay_seconds=2.0)
    scheduler = IngestionScheduler(orchestrator=fake, interval_seconds=60.0)

    first_result: list[IngestionCycleSummary] = []

    def _run_bg() -> None:
        first_result.append(scheduler.run_once())

    worker = threading.Thread(target=_run_bg)
    worker.start()
    assert fake.started_event.wait(timeout=2.0)

    # Triggering while first run holds the lock must skip immediately
    overlap_summary = scheduler.run_once()
    assert overlap_summary.skipped_due_to_overlap is True
    assert len(fake.calls) == 1

    fake.release_event.set()
    worker.join(timeout=2.0)
    assert len(first_result) == 1
    assert first_result[0].skipped_due_to_overlap is False

    # Graceful background start and immediate stop without waiting 60s
    fast_fake = _FakeOrchestrator()
    bg_scheduler = IngestionScheduler(orchestrator=fast_fake, interval_seconds=60.0)
    assert bg_scheduler.start(run_immediately=True) is True
    assert bg_scheduler.start(run_immediately=True) is False  # Duplicate start ignored
    assert fast_fake.started_event.wait(timeout=2.0)

    t0 = time.monotonic()
    bg_scheduler.stop(wait=True, timeout=2.0)
    assert time.monotonic() - t0 < 1.5
    assert not bg_scheduler.is_running


def test_cli_argument_parsing_and_filtered_single_cycle() -> None:
    """Verify CLI parser flags and single-cycle execution with mocked orchestrator."""
    parser = build_parser()
    parsed = parser.parse_args(
        ["--source", "openmeteo_weather", "--zone", "hebbal", "--once", "--strict"]
    )
    assert parsed.source == ["openmeteo_weather"]
    assert parsed.zone == ["hebbal"]
    assert parsed.once is True
    assert parsed.strict is True

    fake = _FakeOrchestrator()
    exit_code = cli_main(
        ["--source", "openmeteo_weather", "--source", "openaq", "--zone", "central_bengaluru"],
        orchestrator=fake,
    )
    assert exit_code == 0
    assert fake.calls == [(("openmeteo_weather", "openaq"), ("central_bengaluru",))]

    # Verify --schedule --max-cycles 1 runs cleanly
    sched_fake = _FakeOrchestrator()
    sched_exit = cli_main(
        ["--schedule", "--interval-minutes", "1", "--max-cycles", "1", "--zone", "hebbal"],
        orchestrator=sched_fake,
    )
    assert sched_exit == 0
    assert len(sched_fake.calls) == 1

    # Verify invalid arguments fail cleanly via SystemExit(2)
    for bad_args in (["--interval-minutes", "0"], ["--zone", "unknown_zone"], ["--once", "--schedule"]):
        with pytest.raises(SystemExit) as exc_info:
            cli_main(bad_args, orchestrator=fake)
        assert exc_info.value.code == 2


def test_failed_cycle_does_not_stop_future_scheduled_cycles() -> None:
    """Verify an exception in one scheduled cycle does not halt subsequent cycles."""
    class _CrashOnceOrchestrator(_FakeOrchestrator):
        def run_cycle(self, *, sources=None, zones=None) -> IngestionCycleSummary:
            if len(self.calls) == 0:
                self.calls.append((None, None))
                raise RuntimeError("Simulated unexpected cycle crash")
            return super().run_cycle(sources=sources, zones=zones)

    flaky = _CrashOnceOrchestrator()
    scheduler = IngestionScheduler(orchestrator=flaky, interval_seconds=0.05)
    scheduler.start(run_immediately=True, max_cycles=2)
    # Wait briefly for 2nd cycle to execute
    deadline = time.monotonic() + 2.0
    while len(flaky.calls) < 2 and time.monotonic() < deadline:
        time.sleep(0.02)
    scheduler.stop(wait=True, timeout=2.0)

    assert len(flaky.calls) == 2


def test_cli_logging_routes_info_and_warning_to_stdout_and_errors_to_stderr(capsys) -> None:
    """Verify INFO/WARNING log to stdout cleanly while ERROR/CRITICAL stay on stderr and summaries flush."""
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    isolated_logger = logging.getLogger("airpulse.test.cli_logging")
    isolated_logger.propagate = False
    isolated_logger.handlers.clear()

    configure_cli_logging(
        logging.INFO,
        target_logger=isolated_logger,
        stdout_stream=out_buf,
        stderr_stream=err_buf,
    )
    # Second call should replace AirPulse CLI handlers cleanly without duplicates
    configure_cli_logging(
        logging.INFO,
        target_logger=isolated_logger,
        stdout_stream=out_buf,
        stderr_stream=err_buf,
    )
    assert len(isolated_logger.handlers) == 2

    isolated_logger.info("Starting cycle cleanly")
    isolated_logger.warning("Transient HTTP 429 retry")
    isolated_logger.error("Permanent failure occurred")
    isolated_logger.critical("Fatal error occurred")

    out_text = out_buf.getvalue()
    err_text = err_buf.getvalue()
    assert "INFO     | airpulse.test.cli_logging | Starting cycle cleanly" in out_text
    assert "WARNING  | airpulse.test.cli_logging | Transient HTTP 429 retry" in out_text
    assert "ERROR" not in out_text
    assert "CRITICAL" not in out_text
    assert "ERROR    | airpulse.test.cli_logging | Permanent failure occurred" in err_text
    assert "CRITICAL | airpulse.test.cli_logging | Fatal error occurred" in err_text
    assert "INFO" not in err_text
    assert "WARNING" not in err_text

    # Verify CLI cycle summary still prints cleanly to stdout
    fake = _FakeOrchestrator()
    exit_code = cli_main(["--source", "openaq", "--zone", "hebbal"], orchestrator=fake)
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "AirPulse Ingestion Cycle | run_id=fake-run-1" in captured.out
