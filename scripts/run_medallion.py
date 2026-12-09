"""CLI runner for AirPulse Milestone 3 Medallion (Bronze -> Silver -> Gold) pipeline.

Examples:
    # Initialize local SQLite tables (or run Alembic migrations first) and execute full pipeline:
    python scripts/run_medallion.py --init-db

    # Process only a selected source:
    python scripts/run_medallion.py --source openmeteo_weather --init-db
"""

import argparse
from collections.abc import Sequence
import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )

    settings = get_settings()
    active_pipeline = pipeline or MedallionPipeline(
        bronze_dir=args.bronze_dir,
        settings=settings,
    )

    summary = active_pipeline.run(
        sources=_resolve_sources(args.source),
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


if __name__ == "__main__":
    raise SystemExit(main())
