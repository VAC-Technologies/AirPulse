"""CLI runner for AirPulse Milestone 7 model monitoring.

Examples:
    python scripts/run_monitoring.py
    python scripts/run_monitoring.py --source-type ground_observation --from-db --json
    python scripts/run_monitoring.py --history --limit 10
"""

import argparse
from collections.abc import Sequence
import json
import logging
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import get_settings  # noqa: E402
from backend.app.features.pipeline import FeatureEngineeringPipeline  # noqa: E402
from backend.app.models.data import VALID_SOURCE_TYPES  # noqa: E402
from backend.app.monitoring.service import (  # noqa: E402
    ModelMonitoringService,
    MonitoringConfig,
    SourceMonitoringReport,
)


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI parser for M7 model monitoring and report inspection."""
    parser = argparse.ArgumentParser(
        description=(
            "Run AirPulse Milestone 7 model monitoring across data quality, covariate drift, "
            "prediction health, model artifacts, and data sufficiency."
        ),
    )
    parser.add_argument(
        "--source-type",
        action="append",
        choices=[*VALID_SOURCE_TYPES, "all"],
        help="Source classification(s) to monitor independently (default: all).",
    )
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument(
        "--input-csv",
        default=None,
        help="Path to M4 feature CSV (default: <FEATURES_OUTPUT_DIR>/pm25_<horizon>h_features.csv).",
    )
    input_group.add_argument(
        "--from-db",
        action="store_true",
        help="Build M4 features read-only in memory from Gold database tables without writing CSVs.",
    )
    parser.add_argument(
        "--models-dir",
        default=None,
        help="Root directory of saved M5 model artifacts (default: MODEL_ARTIFACTS_DIR=models).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for saved JSON/Markdown monitoring reports (default: MODEL_MONITORING_DIR).",
    )
    parser.add_argument(
        "--predictions-json",
        default=None,
        help="Optional JSON or JSONL file supplying prediction records to monitor.",
    )
    parser.add_argument(
        "--min-sufficient-hours",
        type=int,
        default=None,
        help="Minimum distinct observation hours threshold (default: FORECAST_MIN_SUFFICIENT_HOURS=72).",
    )
    parser.add_argument(
        "--history",
        action="store_true",
        help="Inspect recent saved monitoring reports instead of running a new check.",
    )
    parser.add_argument(
        "--latest",
        action="store_true",
        help="Display the latest saved monitoring report(s) for selected source types.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Maximum historical reports to display with --history (default: 20).",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Run monitoring without writing JSON/Markdown report files.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON monitoring report(s) to stdout.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG logging output.",
    )
    return parser


def _normalize_source_types(values: Sequence[str] | None) -> tuple[str, ...]:
    if not values or "all" in values:
        return VALID_SOURCE_TYPES
    deduped: list[str] = []
    for item in values:
        if item not in deduped:
            deduped.append(item)
    return tuple(deduped)


def _load_predictions_file(path_str: str) -> pd.DataFrame:
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"Predictions file not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return pd.DataFrame()
    if text.startswith("["):
        data = json.loads(text)
        return pd.DataFrame(data)
    if text.startswith("{") and "\n" not in text:
        return pd.DataFrame([json.loads(text)])
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return pd.DataFrame(rows)


def _print_monitoring_summary(report: SourceMonitoringReport) -> None:
    dq = report.data_quality
    suff = report.data_sufficiency
    dr = report.drift
    ph = report.prediction_health
    mh = report.model_health

    print(
        f"=== AirPulse Monitoring | source_type={report.source_type} | "
        f"overall={report.overall_status} ==="
    )
    print(
        f"  Sufficiency : {suff['status']} "
        f"({suff['observed_distinct_hours']}h / {suff['required_hours']}h, "
        f"valid_targets={suff['valid_target_rows']})"
    )
    print(
        f"  Data Quality: {dq.status} (rows={dq.total_rows}, dups={dq.duplicate_row_count}, "
        f"neg_pm25={dq.negative_pm25_count}, stale={dq.is_stale}, "
        f"uncovered_zones={len(dq.uncovered_zones)}/10)"
    )
    print(
        f"  Drift (PSI) : {dr.status} (ref={dr.reference_rows}, curr={dr.current_rows}, "
        f"drifted={dr.drifted_features or 'none'})"
    )
    print(
        f"  Predictions : {ph.status} (count={ph.prediction_count}, "
        f"invalid={ph.invalid_count}, negative={ph.negative_count})"
    )
    print(
        f"  Model Health: {mh.status} (available={mh.available_model_count}, "
        f"prod_eligible={mh.production_eligible_count}, "
        f"degradation={mh.degradation_status})"
    )
    if report.report_json_path:
        print(f"  JSON Report : {report.report_json_path}")
    if report.report_markdown_path:
        print(f"  MD Report   : {report.report_markdown_path}")


def main(
    argv: Sequence[str] | None = None,
    *,
    feature_pipeline: FeatureEngineeringPipeline | None = None,
    service: ModelMonitoringService | None = None,
) -> int:
    """CLI entrypoint for AirPulse Milestone 7 monitoring."""
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )

    settings = get_settings()
    source_types = _normalize_source_types(args.source_type)
    active_service = service or ModelMonitoringService(
        settings=settings,
        models_dir=args.models_dir or settings.model_artifacts_dir,
        output_dir=args.output_dir or settings.model_monitoring_dir,
    )

    if args.history:
        if args.limit <= 0:
            parser.error("--limit must be positive.")
        history = active_service.list_monitoring_reports(
            source_type=source_types[0] if len(source_types) == 1 else None,
            limit=args.limit,
        )
        if args.json:
            print(json.dumps(history, indent=2))
        elif not history:
            print("No saved monitoring reports found.")
        else:
            print(f"Saved Monitoring Reports ({len(history)}):")
            for item in history:
                print(
                    f"  {item.get('monitoring_timestamp_utc')} | {item.get('source_type')} | "
                    f"overall={item.get('overall_status')} | {item.get('file')}"
                )
        return 0

    if args.latest:
        latest_items = [
            active_service.load_latest_report(source_type=st) for st in source_types
        ]
        found = [item for item in latest_items if item is not None]
        if args.json:
            print(json.dumps(found, indent=2))
        elif not found:
            print("No saved monitoring reports found for requested source type(s).")
        else:
            for item in found:
                print(
                    f"{item['source_type']} | {item['monitoring_timestamp_utc']} | "
                    f"overall={item['overall_status']} | warnings={len(item.get('warnings', []))}"
                )
        return 0

    horizon = settings.forecast_horizon_hours
    if args.from_db:
        fp = feature_pipeline or FeatureEngineeringPipeline(settings=settings)
        df = fp.build(
            source_types=source_types,
            horizon_hours=horizon,
            drop_missing_target=False,
            save_outputs=False,
        ).dataframe
    else:
        csv_path = Path(
            args.input_csv
            or (Path(settings.features_output_dir) / f"pm25_{horizon}h_features.csv")
        )
        if not csv_path.exists():
            print(
                f"Feature CSV not found: {csv_path}. Run scripts/build_features.py or pass --from-db.",
                file=sys.stderr,
            )
            return 1
        df = pd.read_csv(csv_path)

    predictions_df: pd.DataFrame | None = None
    if args.predictions_json:
        try:
            predictions_df = _load_predictions_file(args.predictions_json)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"Failed to load --predictions-json: {exc}", file=sys.stderr)
            return 1

    cfg = MonitoringConfig(
        horizon_hours=horizon,
        min_sufficient_hours=(
            args.min_sufficient_hours
            if args.min_sufficient_hours is not None
            else settings.forecast_min_sufficient_hours
        ),
        staleness_hours=settings.monitoring_staleness_hours,
        psi_warning_threshold=settings.monitoring_drift_psi_warning,
        psi_critical_threshold=settings.monitoring_drift_psi_critical,
        min_drift_reference_samples=settings.monitoring_min_drift_ref_samples,
        min_drift_current_samples=settings.monitoring_min_drift_curr_samples,
    )

    reports: list[SourceMonitoringReport] = []
    for st in source_types:
        scoped_preds = (
            predictions_df[predictions_df["source_type"] == st].copy()
            if predictions_df is not None and not predictions_df.empty and "source_type" in predictions_df.columns
            else predictions_df
        )
        report = active_service.monitor_source_type(
            df,
            source_type=st,
            predictions=scoped_preds,
            config=cfg,
            save_outputs=not args.no_save,
        )
        reports.append(report)

    if args.json:
        print(json.dumps([r.to_dict() for r in reports], indent=2))
    else:
        for report in reports:
            _print_monitoring_summary(report)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
