"""CLI runner to generate AirPulse read-only historical collection health reports."""

import argparse
from collections.abc import Sequence
import logging
from pathlib import Path
import sys

from sqlalchemy import Engine

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.analysis.collection_health import generate_collection_health_report  # noqa: E402
from backend.app.config import Settings, get_settings  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI parser for the collection health monitoring report."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate a read-only AirPulse historical collection health report "
            "(JSON and Markdown)."
        ),
    )
    parser.add_argument(
        "--bronze-dir",
        default=None,
        help="Override Bronze input directory (default: BRONZE_DATA_DIR=data/bronze).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override report output directory (default: MONITORING_OUTPUT_DIR=data/gold/monitoring).",
    )
    parser.add_argument(
        "--stale-hours",
        type=float,
        default=3.0,
        help="Age threshold in hours above which latest observations are marked stale (default: 3.0).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG logging output.",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    engine: Engine | None = None,
    settings: Settings | None = None,
) -> int:
    """Execute read-only collection health inspection and write JSON/Markdown reports."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.stale_hours <= 0:
        parser.error("--stale-hours must be positive.")

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )

    resolved_settings = settings or get_settings()
    report = generate_collection_health_report(
        engine=engine,
        bronze_dir=args.bronze_dir,
        output_dir=args.output_dir,
        settings=resolved_settings,
        stale_threshold_seconds=float(args.stale_hours) * 3600.0,
        save_outputs=True,
    )

    vol = report.summary["volume"]
    ground = report.summary["ground_pm25_coverage"]
    ty = report.summary["target_yield"]
    print(
        f"AirPulse Collection Health | bronze_files={vol['bronze']['files_total']} | "
        f"silver_rows={vol['silver']['rows_total']} | "
        f"ground_pm25_zones={ground['zones_with_verified_coverage']}/10 | "
        f"targets(ground/model)={ty['ground_observation_valid_targets']}/{ty['model_forecast_valid_targets']}"
    )
    print(f"  JSON Report     : {report.report_json_path}")
    print(f"  Markdown Report : {report.report_markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
