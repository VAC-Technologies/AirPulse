"""Lightweight, overlap-safe local scheduler for AirPulse Milestone 2 ingestion."""

from collections.abc import Sequence
import inspect
import logging
import signal
import threading
import time
import uuid

from backend.app.config import Settings, get_settings
from backend.app.config.zones import Zone
from backend.app.ingestion.http_client import utc_now
from backend.app.ingestion.orchestrator import IngestionOrchestrator, VALID_SOURCES
from backend.app.ingestion.schemas import (
    IngestionCycleSummary,
    IngestionTaskStatus,
)

logger = logging.getLogger(__name__)

_SINGLETON_LOCK = threading.Lock()
_SCHEDULER_INSTANCE: "IngestionScheduler | None" = None


def resolve_provider_interval_minutes(source: str, settings: Settings) -> int:
    """Return configured execution interval in minutes for an ingestion provider."""
    mapping = {
        "openaq": settings.openaq_interval_minutes,
        "openmeteo_weather": settings.openmeteo_weather_interval_minutes,
        "openmeteo_air_quality": settings.openmeteo_air_quality_interval_minutes,
    }
    return mapping.get(source, settings.ingestion_interval_minutes)


def resolve_schedule_interval_seconds(
    sources: Sequence[str] | None,
    settings: Settings,
    *,
    override_minutes: int | None = None,
) -> float:
    """Resolve schedule cadence in seconds, honoring explicit overrides and provider defaults."""
    if override_minutes is not None:
        return float(override_minutes * 60)
    if sources is not None and len(sources) == 1:
        return float(resolve_provider_interval_minutes(sources[0], settings) * 60)
    return float(settings.ingestion_interval_minutes * 60)


class IngestionScheduler:
    """Schedules periodic AirPulse Bronze ingestion without overlapping runs."""

    def __init__(
        self,
        *,
        orchestrator: IngestionOrchestrator | None = None,
        settings: Settings | None = None,
        interval_seconds: float | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.orchestrator = orchestrator or IngestionOrchestrator(settings=self.settings)
        resolved_interval = (
            interval_seconds
            if interval_seconds is not None
            else float(self.settings.ingestion_interval_minutes * 60)
        )
        if resolved_interval <= 0:
            raise ValueError("Scheduler interval must be positive.")
        self.interval_seconds = resolved_interval

        self._lifecycle_lock = threading.Lock()
        self._job_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        """Return True when the background scheduler loop is active."""
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_job_active(self) -> bool:
        """Return True when an ingestion cycle currently holds the execution lock."""
        return self._job_lock.locked()

    def run_once(
        self,
        *,
        sources: Sequence[str] | None = None,
        zones: Sequence[Zone] | None = None,
    ) -> IngestionCycleSummary:
        """Execute a single ingestion cycle while preventing concurrent overlaps."""
        acquired = self._job_lock.acquire(blocking=False)
        if not acquired:
            now = utc_now()
            logger.warning(
                "Skipping scheduled ingestion cycle because a previous run is still active."
            )
            return IngestionCycleSummary(
                run_id=uuid.uuid4().hex,
                started_at=now,
                completed_at=now,
                duration_seconds=0.0,
                status=IngestionTaskStatus.PARTIAL_SUCCESS,
                skipped_due_to_overlap=True,
            )

        t0 = time.monotonic()
        try:
            logger.info("Scheduled ingestion job started.")
            run_sig = inspect.signature(self.orchestrator.run_cycle)
            kwargs: dict[str, object] = {"sources": sources, "zones": zones}
            if "stop_event" in run_sig.parameters:
                kwargs["stop_event"] = self._stop_event
            summary = self.orchestrator.run_cycle(**kwargs)  # type: ignore[arg-type]
            logger.info(
                "Scheduled ingestion job finished (run_id=%s, status=%s, duration=%.3fs).",
                summary.run_id,
                summary.status.value,
                time.monotonic() - t0,
            )
            return summary
        except Exception:
            logger.exception(
                "Scheduled ingestion job failed unexpectedly after %.3fs.",
                time.monotonic() - t0,
            )
            raise
        finally:
            self._job_lock.release()

    def _run_loop(
        self,
        *,
        sources: Sequence[str] | None = None,
        zones: Sequence[Zone] | None = None,
        run_immediately: bool = True,
        max_cycles: int | None = None,
    ) -> None:
        """Repeatedly trigger ingestion cycles until stopped or max_cycles reached."""
        cycles_executed = 0
        if run_immediately and not self._stop_event.is_set():
            try:
                self.run_once(sources=sources, zones=zones)
            except Exception:
                # Logged in run_once; keep scheduler alive for future ticks.
                pass
            cycles_executed += 1

        while not self._stop_event.is_set():
            if max_cycles is not None and cycles_executed >= max_cycles:
                break
            interrupted = self._stop_event.wait(timeout=self.interval_seconds)
            if interrupted or self._stop_event.is_set():
                break
            try:
                self.run_once(sources=sources, zones=zones)
            except Exception:
                pass
            cycles_executed += 1

        logger.info("Scheduler loop exited cleanly after %d cycle(s).", cycles_executed)

    def start(
        self,
        *,
        sources: Sequence[str] | None = None,
        zones: Sequence[Zone] | None = None,
        run_immediately: bool = True,
        max_cycles: int | None = None,
    ) -> bool:
        """Start the background scheduler thread if it is not already running."""
        with self._lifecycle_lock:
            if self.is_running:
                logger.warning("Scheduler is already running; ignoring duplicate start call.")
                return False

            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                kwargs={
                    "sources": tuple(sources) if sources is not None else None,
                    "zones": tuple(zones) if zones is not None else None,
                    "run_immediately": run_immediately,
                    "max_cycles": max_cycles,
                },
                name="airpulse-ingestion-scheduler",
                daemon=True,
            )
            self._thread.start()
            logger.info(
                "Started AirPulse ingestion scheduler (interval=%.1fs).",
                self.interval_seconds,
            )
            return True

    def stop(self, *, wait: bool = True, timeout: float = 30.0) -> None:
        """Signal the scheduler loop to stop and optionally wait for graceful exit."""
        with self._lifecycle_lock:
            self._stop_event.set()
            thread = self._thread

        if wait and thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
            if thread.is_alive():
                logger.warning("Scheduler thread did not exit within %.1fs timeout.", timeout)
            else:
                logger.info("AirPulse ingestion scheduler stopped gracefully.")

        with self._lifecycle_lock:
            if self._thread is thread and (thread is None or not thread.is_alive()):
                self._thread = None

    def run_forever(
        self,
        *,
        sources: Sequence[str] | None = None,
        zones: Sequence[Zone] | None = None,
        run_immediately: bool = True,
        max_cycles: int | None = None,
    ) -> None:
        """Run the scheduler in the foreground with SIGINT/SIGTERM graceful shutdown."""
        self._stop_event.clear()

        def _handle_signal(signum: int, _frame: object) -> None:
            logger.info("Received signal %s; initiating graceful scheduler shutdown.", signum)
            self._stop_event.set()

        previous_handlers: dict[int, object] = {}
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                try:
                    previous_handlers[sig] = signal.getsignal(sig)
                    signal.signal(sig, _handle_signal)
                except (ValueError, OSError):
                    pass

        try:
            self._run_loop(
                sources=sources,
                zones=zones,
                run_immediately=run_immediately,
                max_cycles=max_cycles,
            )
        finally:
            for sig, prev in previous_handlers.items():
                try:
                    signal.signal(sig, prev)
                except (ValueError, OSError):
                    pass


def get_scheduler(
    *,
    settings: Settings | None = None,
    interval_seconds: float | None = None,
) -> IngestionScheduler:
    """Return the process-wide IngestionScheduler singleton without starting it."""
    global _SCHEDULER_INSTANCE
    with _SINGLETON_LOCK:
        if _SCHEDULER_INSTANCE is None:
            _SCHEDULER_INSTANCE = IngestionScheduler(
                settings=settings,
                interval_seconds=interval_seconds,
            )
        return _SCHEDULER_INSTANCE


def reset_scheduler_instance() -> None:
    """Stop and clear the process-wide scheduler singleton (primarily for tests)."""
    global _SCHEDULER_INSTANCE
    with _SINGLETON_LOCK:
        instance = _SCHEDULER_INSTANCE
        _SCHEDULER_INSTANCE = None
    if instance is not None:
        instance.stop(wait=True, timeout=5.0)
