"""CLI runner for AirPulse Milestone 3 Medallion (Bronze -> Silver -> Gold) pipeline.

Examples:
    # Initialize local SQLite tables (or run Alembic migrations first) and execute full pipeline:
    python scripts/run_medallion.py --init-db

    # Process only a selected source:
    python scripts/run_medallion.py --source openmeteo_weather --init-db
"""

import argparse
from collections.abc import Sequence
from contextlib import ExitStack
import logging
from pathlib import Path
import signal
import sys
import threading

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.common.locks import CrossProcessLock, ProcessLockError  # noqa: E402
from backend.app.config import get_settings  # noqa: E402
from backend.app.ingestion.orchestrator import VALID_SOURCES  # noqa: E402
from backend.app.medallion.pipeline import MedallionPipeline, MedallionPipelineSummary  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI parser for the Medallion pipeline."""
    parser = argparse.ArgumentParser(
        description="Run AirPulse M3 Bronze -> Silver -> Gold Medallion pipeline.",
    )
    parser.add_argument(
        "--source",
        action="append",
        choices=[*VALID_SOURCES, "all"],
        help="Optional data source to process (repeatable). Defaults to all sources.",
    )
    parser.add_argument(
        "--bronze-dir",
        default=None,
        help="Override the Bronze input directory (default: BRONZE_DATA_DIR=data/bronze).",
    )
    parser.add_argument(
        "--init-db",
        action="store_true",
        help="Ensure database tables exist before running (helpful for local SQLite).",
    )
    parser.add_argument(
        "--skip-silver",
        action="store_true",
        help="Skip Bronze -> Silver ingestion and run Gold aggregation only.",
    )
    parser.add_argument(
        "--skip-gold",
        action="store_true",
        help="Run Bronze -> Silver only without updating Gold tables.",
    )
    parser.add_argument(
        "--schedule",
        action="store_true",
        help="Run Medallion processing on a repeated interval until stopped.",
    )
    parser.add_argument(
        "--interval-minutes",
        type=int,
        default=None,
        help="Scheduler interval in minutes (default: MEDALLION_INTERVAL_MINUTES=60).",
    )
    parser.add_argument(
        "--max-cycles",
        type=int,
        default=None,
        help="Optional maximum number of runs when --schedule is set.",
    )
    parser.add_argument(
        "--lock-timeout-seconds",
        type=float,
        default=5.0,
        help="Seconds to wait for concurrent Medallion lock before failing (default: 5.0).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero on partial_success as well as failed.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG logging output.",
    )
    return parser


def _resolve_sources(raw_sources: Sequence[str] | None) -> tuple[str, ...] | None:
    if not raw_sources or "all" in raw_sources:
        return None
    deduped: list[str] = []
    for src in raw_sources:
        if src not in deduped:
            deduped.append(src)
    return tuple(deduped)


def print_medallion_summary(summary: MedallionPipelineSummary) -> None:
    """Print a structured execution summary for the Medallion run."""
    print(
        f"AirPulse Medallion Pipeline | run_id={summary.run_id} | "
        f"status={summary.status} | duration={summary.duration_seconds:.3f}s"
    )
    print(
        f"  Bronze Files : scanned={summary.silver.files_scanned} | "
        f"succeeded={summary.silver.files_succeeded} | failed={summary.silver.files_failed}"
    )
    print(
        f"  Silver Layer : processed={summary.silver.records_processed} | "
        f"inserted={summary.silver.records_inserted} | updated={summary.silver.records_updated} | "
        f"skipped={summary.silver.records_skipped} | rejected={summary.silver.records_rejected} "
        f"(rejected_skipped={summary.silver.rejected_skipped})"
    )
    print(
        f"  Gold Layer   : silver_scanned={summary.gold.silver_rows_scanned} | "
        f"aq_hourly={summary.gold.aq_rows_upserted} | "
        f"weather_hourly={summary.gold.weather_rows_upserted} | "
        f"zone_summaries={summary.gold.zone_summary_rows_upserted}"
    )
    if summary.silver.failed_files:
        print("  File Failures:")
        for item in summary.silver.failed_files:
            print(f"    - {item}")


def main(
    argv: Sequence[str] | None = None,
    *,
    pipeline: MedallionPipeline | None = None,
) -> int:
    """CLI entrypoint for running the AirPulse Medallion pipeline."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.skip_silver and args.skip_gold:
        parser.error("Cannot specify both --skip-silver and --skip-gold.")
    if args.interval_minutes is not None and args.interval_minutes <= 0:
        parser.error("--interval-minutes must be a positive integer.")
    if args.max_cycles is not None and args.max_cycles <= 0:
        parser.error("--max-cycles must be a positive integer.")

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )

    settings = get_settings()
    resolved_sources = _resolve_sources(args.source)
    active_pipeline = pipeline or MedallionPipeline(
        bronze_dir=args.bronze_dir,
        settings=settings,
    )

    def _run_locked_once() -> int:
        with ExitStack() as stack:
            if pipeline is None:
                lock_path = Path(settings.process_lock_dir) / "medallion.lock"
                try:
                    stack.enter_context(
                        CrossProcessLock(
                            lock_path,
                            operation="medallion",
                            timeout_seconds=args.lock_timeout_seconds,
                        )
                    )
                except ProcessLockError as exc:
                    logging.error("%s", exc)
                    print(f"Lock conflict: {exc}", file=sys.stderr)
                    return 2

            summary = active_pipeline.run(
                sources=resolved_sources,
                run_silver=not args.skip_silver,
                run_gold=not args.skip_gold,
                auto_init_db=args.init_db,
            )
            print_medallion_summary(summary)

            if summary.status == "failed":
                return 1
            if args.strict and summary.status == "partial_success":
                return 1
            return 0

    if not args.schedule:
        return _run_locked_once()

    interval_minutes = args.interval_minutes or settings.medallion_interval_minutes
    interval_seconds = float(interval_minutes * 60)
    stop_event = threading.Event()

    def _handle_signal(_signum: int, _frame: object) -> None:
        stop_event.set()

    prev_handlers: dict[int, object] = {}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _handle_signal)
            except (ValueError, OSError):
                pass

    cycles = 0
    try:
        while not stop_event.is_set():
            _run_locked_once()
            cycles += 1
            if args.max_cycles is not None and cycles >= args.max_cycles:
                break
            if stop_event.wait(timeout=interval_seconds):
                break
    finally:
        for sig, prev in prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except (ValueError, OSError):
                pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
