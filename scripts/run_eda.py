"""CLI runner for AirPulse Milestone 4 Exploratory Data Analysis (EDA).

Examples:
    python scripts/run_eda.py
    python scripts/run_eda.py --source openmeteo_air_quality --zone central_bengaluru
    python scripts/run_eda.py --no-plots --output-dir data/gold/eda
"""

import argparse
from collections.abc import Sequence
import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.analysis.eda import EDAReport, GoldEDAAnalyzer  # noqa: E402
from backend.app.config import get_settings  # noqa: E402
from backend.app.config.zones import ZONES_BY_ID  # noqa: E402
from backend.app.ingestion.orchestrator import VALID_SOURCES  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI parser for Gold Exploratory Data Analysis."""
    parser = argparse.ArgumentParser(
        description="Run AirPulse M4 Exploratory Data Analysis on Gold tables.",
    )
    parser.add_argument(
        "--source",
        action="append",
        choices=[*VALID_SOURCES, "all"],
        help="Optional data source filter (repeatable).",
    )
    parser.add_argument(
        "--source-type",
        action="append",
        choices=["ground_observation", "model_forecast", "all"],
        help="Optional source classification filter (repeatable).",
    )
    parser.add_argument(
        "--zone",
        action="append",
        choices=[*sorted(ZONES_BY_ID.keys()), "all"],
        help="Optional Bengaluru zone ID filter (repeatable).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for EDA reports and PNG charts (default: EDA_OUTPUT_DIR=data/gold/eda).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip Matplotlib/Seaborn PNG generation and write JSON/Markdown reports only.",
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


def print_eda_summary(report: EDAReport) -> None:
    """Print a concise summary of generated EDA artifacts."""
    summary = report.summary
    print(
        f"AirPulse Gold EDA | has_data={summary.get('has_data')} | "
        f"aq_rows={summary.get('gold_air_quality_rows', 0)} | "
        f"weather_rows={summary.get('gold_weather_rows', 0)}"
    )
    print(f"  JSON Report     : {report.report_json_path}")
    print(f"  Markdown Report : {report.report_markdown_path}")
    print(f"  Plots Generated : {len(report.generated_plots)}")
    for plot_path in report.generated_plots:
        print(f"    - {plot_path.name}")


def main(
    argv: Sequence[str] | None = None,
    *,
    analyzer: GoldEDAAnalyzer | None = None,
) -> int:
    """CLI entrypoint for AirPulse M4 EDA."""
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )

    settings = get_settings()
    active_analyzer = analyzer or GoldEDAAnalyzer(settings=settings)
    report = active_analyzer.analyze(
        output_dir=args.output_dir,
        sources=_normalize_filter(args.source),
        source_types=_normalize_filter(args.source_type),
        zones=_normalize_filter(args.zone),
        generate_plots=not args.no_plots,
    )
    print_eda_summary(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
