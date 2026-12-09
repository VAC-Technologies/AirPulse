"""Command-line runner for AirPulse Milestone 2 automated Bronze ingestion.

Examples:
    # Run one complete ingestion cycle across all sources and all 10 zones:
    python scripts/run_ingestion.py

    # Run a single source for a single zone:
    python scripts/run_ingestion.py --source openmeteo_weather --zone central_bengaluru

    # Start the repeated scheduler (default 15-minute interval from config):
    python scripts/run_ingestion.py --schedule
"""

import argparse
from collections.abc import Sequence
from contextlib import ExitStack
import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.common.locks import CrossProcessLock, ProcessLockError  # noqa: E402
from backend.app.config import get_settings  # noqa: E402
from backend.app.config.zones import ZONES_BY_ID, get_all_zones, get_zone_by_id  # noqa: E402
from backend.app.ingestion.orchestrator import IngestionOrchestrator, VALID_SOURCES  # noqa: E402
from backend.app.ingestion.scheduler import (  # noqa: E402
    IngestionScheduler,
    resolve_schedule_interval_seconds,
)
from backend.app.ingestion.schemas import IngestionCycleSummary, IngestionTaskStatus  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for AirPulse ingestion."""
    parser = argparse.ArgumentParser(
        description="Run AirPulse M2 Bronze data ingestion (single cycle or scheduled).",
    )
    parser.add_argument(
        "--source",
        action="append",
        choices=[*VALID_SOURCES, "all"],
        help=(
            "Data source to ingest (repeatable). Defaults to all sources: "
            + ", ".join(VALID_SOURCES)
        ),
    )
    parser.add_argument(
        "--zone",
        action="append",
        choices=[*sorted(ZONES_BY_ID.keys()), "all"],
        help="Target Bengaluru zone ID to ingest (repeatable). Defaults to all 10 zones.",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--once",
        action="store_true",
        help="Run a single ingestion cycle and exit (default behavior).",
    )
    mode_group.add_argument(
        "--schedule",
        action="store_true",
        help="Start the repeated local scheduler instead of running only once.",
    )
    parser.add_argument(
        "--interval-minutes",
        type=int,
        default=None,
        help=(
            "Override the scheduler interval in minutes (defaults: openaq=30m, "
            "openmeteo_weather=60m, openmeteo_air_quality=60m, all=15m)."
        ),
    )
    parser.add_argument(
        "--max-cycles",
        type=int,
        default=None,
        help="Optional maximum number of cycles to execute in --schedule mode.",
    )
    parser.add_argument(
        "--lock-timeout-seconds",
        type=float,
        default=0.0,
        help="Seconds to wait for an active cross-process lock before failing (default: 0.0).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with non-zero status on partial_success as well as failed.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG logging output.",
    )
    return parser


def _resolve_sources(raw_sources: Sequence[str] | None) -> tuple[str, ...]:
    if not raw_sources or "all" in raw_sources:
        return VALID_SOURCES
    deduped: list[str] = []
    for src in raw_sources:
        if src not in deduped:
            deduped.append(src)
    return tuple(deduped)


def _resolve_zones(raw_zones: Sequence[str] | None):
    if not raw_zones or "all" in raw_zones:
        return get_all_zones()
    deduped = []
    seen = set()
    for zone_id in raw_zones:
        if zone_id not in seen:
            deduped.append(get_zone_by_id(zone_id))
            seen.add(zone_id)
    return tuple(deduped)


class _BelowErrorFilter(logging.Filter):
    """Allow DEBUG, INFO, and WARNING records while routing ERROR+ to stderr."""

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno < logging.ERROR


def configure_cli_logging(
    level: int,
    *,
    target_logger: logging.Logger | None = None,
    stdout_stream=None,
    stderr_stream=None,
) -> logging.Logger:
    """Configure CLI logging with INFO/WARNING on stdout and ERROR/CRITICAL on stderr."""
    logger = target_logger or logging.getLogger()
    logger.setLevel(level)

    # Preserve non-AirPulse handlers (including pytest LogCaptureHandler) and avoid duplicates.
    logger.handlers = [
        h
        for h in logger.handlers
        if not getattr(h, "_airpulse_cli_handler", False)
    ]

    formatter = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")

    out_handler = logging.StreamHandler(stdout_stream if stdout_stream is not None else sys.stdout)
    out_handler.setLevel(level)
    out_handler.addFilter(_BelowErrorFilter())
    out_handler.setFormatter(formatter)
    out_handler._airpulse_cli_handler = True  # type: ignore[attr-defined]

    err_handler = logging.StreamHandler(stderr_stream if stderr_stream is not None else sys.stderr)
    err_handler.setLevel(logging.ERROR)
    err_handler.setFormatter(formatter)
    err_handler._airpulse_cli_handler = True  # type: ignore[attr-defined]

    logger.addHandler(out_handler)
    logger.addHandler(err_handler)
    return logger


def print_cycle_summary(summary: IngestionCycleSummary) -> None:
    """Print a concise human-readable execution summary without secrets."""
    print(
        f"AirPulse Ingestion Cycle | run_id={summary.run_id} | "
        f"status={summary.status.value} | duration={summary.duration_seconds:.3f}s",
        flush=True,
    )
    for source_name, src in summary.sources.items():
        print(
            f"  - {source_name:22s} | status={src.status.value:15s} | "
            f"zones(ok/part/fail)={src.zones_succeeded}/{src.zones_partial}/{src.zones_failed} | "
            f"fetched={src.total_records_fetched} | written={src.total_records_written} | "
            f"skipped={src.total_duplicates_skipped}",
            flush=True,
        )
        if src.error is not None:
            print(f"    error: {src.error.error_type}: {src.error.message}", flush=True)


def main(
    argv: Sequence[str] | None = None,
    *,
    orchestrator: IngestionOrchestrator | None = None,
) -> int:
    """CLI entrypoint for single-cycle or scheduled AirPulse Bronze ingestion."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.interval_minutes is not None and args.interval_minutes <= 0:
        parser.error("--interval-minutes must be a positive integer.")
    if args.max_cycles is not None and args.max_cycles <= 0:
        parser.error("--max-cycles must be a positive integer.")

    configure_cli_logging(logging.DEBUG if args.verbose else logging.INFO)

    settings = get_settings()
    sources = _resolve_sources(args.source)
    zones = _resolve_zones(args.zone)
    active_orchestrator = orchestrator or IngestionOrchestrator(settings=settings)

    with ExitStack() as stack:
        if orchestrator is None:
            lock_dir = Path(settings.process_lock_dir)
            try:
                for src in sorted(sources):
                    stack.enter_context(
                        CrossProcessLock(
                            lock_dir / f"ingestion_{src}.lock",
                            operation=f"ingestion:{src}",
                            timeout_seconds=args.lock_timeout_seconds,
                        )
                    )
            except ProcessLockError as exc:
                logging.error("%s", exc)
                print(f"Lock conflict: {exc}", file=sys.stderr)
                return 2

        if args.schedule:
            interval_seconds = resolve_schedule_interval_seconds(
                sources,
                settings,
                override_minutes=args.interval_minutes,
            )
            scheduler = IngestionScheduler(
                orchestrator=active_orchestrator,
                settings=settings,
                interval_seconds=interval_seconds,
            )
            scheduler.run_forever(
                sources=sources,
                zones=zones,
                run_immediately=True,
                max_cycles=args.max_cycles,
            )
            return 0

        summary = active_orchestrator.run_cycle(sources=sources, zones=zones)
        print_cycle_summary(summary)

        if summary.status == IngestionTaskStatus.FAILED:
            return 1
        if args.strict and summary.status == IngestionTaskStatus.PARTIAL_SUCCESS:
            return 1
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
