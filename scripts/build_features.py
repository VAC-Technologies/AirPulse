"""CLI runner for AirPulse Milestone 4 leakage-free feature engineering.

Examples:
    python scripts/build_features.py
    python scripts/build_features.py --source openmeteo_air_quality --zone central_bengaluru
    python scripts/build_features.py --drop-missing-target --horizon-hours 3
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
from backend.app.config.zones import ZONES_BY_ID  # noqa: E402
from backend.app.features.pipeline import (  # noqa: E402
    AmbiguousWeatherSourceError,
    FeatureBuildResult,
    FeatureEngineeringPipeline,
)
from backend.app.ingestion.orchestrator import VALID_SOURCES  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI parser for M4 feature engineering."""
    parser = argparse.ArgumentParser(
        description="Build AirPulse M4 time-aligned PM2.5 forecasting features from Gold tables.",
    )
    parser.add_argument(
        "--source",
        action="append",
        choices=[*VALID_SOURCES, "all"],
        help="Optional air-quality source filter (repeatable).",
    )
    parser.add_argument(
        "--source-type",
        action="append",
        choices=["ground_observation", "model_forecast", "all"],
        help="Optional air-quality source classification filter (repeatable).",
    )
    parser.add_argument(
        "--zone",
        action="append",
        choices=[*sorted(ZONES_BY_ID.keys()), "all"],
        help="Optional Bengaluru zone ID filter (repeatable).",
    )
    parser.add_argument(
        "--horizon-hours",
        type=int,
        default=None,
        help="Forecast target horizon in hours (default: FORECAST_HORIZON_HOURS=3).",
    )
    parser.add_argument(
        "--drop-missing-target",
        action="store_true",
        help="Drop rows whose t + horizon target PM2.5 value is missing.",
    )
    parser.add_argument(
        "--weather-source",
        default=None,
        help="Explicit weather source name to join (default: WEATHER_SOURCE env var if set).",
    )
    parser.add_argument(
        "--weather-source-priority",
        default=None,
        help=(
            "Comma-separated weather source priority order for resolving multiple weather "
            "sources (default: WEATHER_SOURCE_PRIORITY=openmeteo_weather)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for generated feature CSV and metadata (default: FEATURES_OUTPUT_DIR).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG logging output.",
    )
    return parser


def _normalize_filter(values: Sequence[str] | None) -> tuple[str, ...] | None:
    if not values or "all" in values:
        return None
    deduped: list[str] = []
    for item in values:
        if item not in deduped:
            deduped.append(item)
    return tuple(deduped)


def print_feature_summary(result: FeatureBuildResult) -> None:
    """Print a concise summary of the generated feature dataset."""
    meta = result.metadata
    print(
        f"AirPulse Feature Engineering | rows={meta['row_count']} | "
        f"valid_targets={meta['target_non_null_count']} | "
        f"horizon={meta['forecast_horizon_hours']}h"
    )
    print(f"  Zones    : {', '.join(meta['zones_present']) or 'none'}")
    print(f"  Sources  : {', '.join(meta['aq_sources_present']) or 'none'}")
    print(f"  Columns  : {len(meta['columns'])}")
    if result.output_csv_path:
        print(f"  CSV Path : {result.output_csv_path}")
    if result.metadata_json_path:
        print(f"  Metadata : {result.metadata_json_path}")


def main(
    argv: Sequence[str] | None = None,
    *,
    pipeline: FeatureEngineeringPipeline | None = None,
) -> int:
    """CLI entrypoint for building AirPulse M4 forecasting features."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.horizon_hours is not None and args.horizon_hours <= 0:
        parser.error("--horizon-hours must be a positive integer.")

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )

    settings = get_settings()
    active_pipeline = pipeline or FeatureEngineeringPipeline(settings=settings)
    priority_list = (
        tuple(p.strip() for p in args.weather_source_priority.split(",") if p.strip())
        if args.weather_source_priority is not None
        else None
    )
    try:
        result = active_pipeline.build(
            output_dir=args.output_dir,
            sources=_normalize_filter(args.source),
            source_types=_normalize_filter(args.source_type),
            zones=_normalize_filter(args.zone),
            horizon_hours=args.horizon_hours,
            drop_missing_target=args.drop_missing_target,
            weather_source=args.weather_source,
            weather_source_priority=priority_list,
            save_outputs=True,
        )
    except AmbiguousWeatherSourceError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print_feature_summary(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
