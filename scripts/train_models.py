"""CLI runner for AirPulse Milestone 5 PM2.5 forecasting training & evaluation.

Examples:
    python scripts/train_models.py --source-type ground_observation
    python scripts/train_models.py --source-type all --from-db --no-save
    python scripts/train_models.py --input-csv data/gold/features/pm25_3h_features.csv --json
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
from backend.app.models.artifacts import ModelArtifactStore  # noqa: E402
from backend.app.models.data import VALID_SOURCE_TYPES  # noqa: E402
from backend.app.models.estimators import SUPPORTED_MODEL_NAMES  # noqa: E402
from backend.app.models.trainer import (  # noqa: E402
    ForecastTrainingPipeline,
    SourceTrainingReport,
    TrainingConfig,
)


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI parser for M5 model training and evaluation."""
    parser = argparse.ArgumentParser(
        description=(
            "Train and chronologically evaluate AirPulse M5 3-hour PM2.5 forecasting "
            "models with strict ground_observation vs model_forecast separation."
        ),
    )
    parser.add_argument(
        "--source-type",
        action="append",
        choices=[*VALID_SOURCE_TYPES, "all"],
        help="Source classification(s) to train independently (default: all).",
    )
    parser.add_argument(
        "--model",
        action="append",
        choices=[*SUPPORTED_MODEL_NAMES, "all"],
        help="Model(s) to evaluate/train (default: all).",
    )
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--input-csv",
        default=None,
        help="Path to M4 feature CSV (default: <FEATURES_OUTPUT_DIR>/pm25_<horizon>h_features.csv).",
    )
    source_group.add_argument(
        "--from-db",
        action="store_true",
        help="Build M4 features read-only in memory from Gold database tables without writing files.",
    )
    parser.add_argument(
        "--models-dir",
        default=None,
        help="Directory for saved model artifacts (default: MODEL_ARTIFACTS_DIR=models).",
    )
    parser.add_argument(
        "--horizon-hours",
        type=int,
        default=None,
        help="Target forecast horizon in hours (default: FORECAST_HORIZON_HOURS=3).",
    )
    parser.add_argument(
        "--embargo-hours",
        type=int,
        default=None,
        help="Minimum embargo gap between chronological partitions (default: FORECAST_EMBARGO_HOURS=3).",
    )
    parser.add_argument(
        "--min-sufficient-hours",
        type=int,
        default=None,
        help="Minimum distinct hours required before reporting valid evaluation metrics (default: 72).",
    )
    parser.add_argument(
        "--min-r2-samples",
        type=int,
        default=None,
        help="Minimum split sample size required to compute R^2 (default: 30).",
    )
    parser.add_argument(
        "--allow-insufficient-data",
        action="store_true",
        help=(
            "Run preliminary model fitting even when dataset history fails sufficiency checks "
            "(results remain flagged as insufficient in metadata)."
        ),
    )
    parser.add_argument(
        "--require-sufficient",
        action="store_true",
        help="Exit with code 2 if any requested source_type fails data sufficiency checks.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Skip persisting model.joblib and metadata.json artifacts to disk.",
    )
    parser.add_argument(
        "--track-mlflow",
        action="store_true",
        help="Log each source_type training report and model artifact to MLflow.",
    )
    parser.add_argument(
        "--mlflow-tracking-uri",
        default=None,
        help="Override MLFLOW_TRACKING_URI when --track-mlflow is enabled.",
    )
    parser.add_argument(
        "--mlflow-artifact-dir",
        default=None,
        help="Override MLFLOW_ARTIFACT_DIR when --track-mlflow is enabled.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output the complete structured training report as JSON.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG logging.",
    )
    return parser


def _normalize_choices(values: Sequence[str] | None, defaults: tuple[str, ...]) -> tuple[str, ...]:
    if not values or "all" in values:
        return defaults
    deduped: list[str] = []
    for item in values:
        if item not in deduped:
            deduped.append(item)
    return tuple(deduped)


def _format_metrics(metrics: dict | None) -> str:
    if not metrics:
        return "not_reported"
    r2_str = f"{metrics['r2']:.4f}" if metrics.get("r2") is not None else "n/a"
    return (
        f"n={metrics['sample_count']} MAE={metrics['mae']:.4f} "
        f"RMSE={metrics['rmse']:.4f} R2={r2_str}"
    )


def print_training_report(report: SourceTrainingReport) -> None:
    """Print a concise human-readable training summary for one source type."""
    ds = report.data_summary
    print(f"=== AirPulse M5 Training | source_type={report.source_type} | status={report.status} ===")
    print(
        f"  Dataset  : input={ds.total_input_rows} source_rows={ds.source_filtered_rows} "
        f"eligible={ds.eligible_rows} distinct_hours={ds.distinct_timestamps} "
        f"zones={len(ds.zones_present)}"
    )
    if ds.time_range_start_utc and ds.time_range_end_utc:
        print(f"  Range UTC: {ds.time_range_start_utc} .. {ds.time_range_end_utc}")
    if report.split_summary:
        sp = report.split_summary
        print(
            f"  Splits   : train={len(sp.train_df)} val={len(sp.val_df)} test={len(sp.test_df)} "
            f"(embargo={sp.embargo_hours}h, dropped={sp.embargo_dropped_rows} rows)"
        )
    if report.sufficiency_warnings:
        for warning in report.sufficiency_warnings:
            print(f"  WARNING  : {warning}")
    for model_name, outcome in report.models.items():
        print(
            f"  Model [{model_name}] status={outcome.status}"
            + (f" version={outcome.model_version}" if outcome.model_version else "")
        )
        if outcome.status == "trained":
            print(f"    Val  : {_format_metrics(outcome.validation_metrics)}")
            print(f"    Test : {_format_metrics(outcome.test_metrics)}")
        elif outcome.notes:
            print(f"    Note : {outcome.notes[0]}")


def main(
    argv: Sequence[str] | None = None,
    *,
    feature_pipeline: FeatureEngineeringPipeline | None = None,
    training_pipeline: ForecastTrainingPipeline | None = None,
) -> int:
    """CLI entrypoint for training M5 PM2.5 forecasting models."""
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )

    settings = get_settings()
    horizon = args.horizon_hours if args.horizon_hours is not None else settings.forecast_horizon_hours
    if horizon <= 0:
        parser.error("--horizon-hours must be a positive integer.")

    embargo = (
        args.embargo_hours
        if args.embargo_hours is not None
        else max(settings.forecast_embargo_hours, horizon)
    )
    if embargo < horizon:
        parser.error(f"--embargo-hours ({embargo}) must be >= --horizon-hours ({horizon}).")

    min_sufficient_hours = (
        args.min_sufficient_hours
        if args.min_sufficient_hours is not None
        else settings.forecast_min_sufficient_hours
    )
    min_r2_samples = (
        args.min_r2_samples
        if args.min_r2_samples is not None
        else settings.forecast_min_r2_samples
    )

    source_types = _normalize_choices(args.source_type, VALID_SOURCE_TYPES)
    model_names = _normalize_choices(args.model, SUPPORTED_MODEL_NAMES)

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

    models_dir = args.models_dir or settings.model_artifacts_dir
    tp = training_pipeline or ForecastTrainingPipeline(
        settings=settings,
        artifact_store=ModelArtifactStore(models_dir),
    )

    cfg = TrainingConfig(
        horizon_hours=horizon,
        embargo_hours=embargo,
        random_seed=settings.forecast_random_seed,
        min_sufficient_hours=min_sufficient_hours,
        min_r2_samples=min_r2_samples,
        allow_insufficient_data=bool(args.allow_insufficient_data),
    )

    reports: list[SourceTrainingReport] = []
    for source_type in source_types:
        report = tp.train_for_source_type(
            df,
            source_type=source_type,
            model_names=model_names,
            config=cfg,
            save_artifacts=not args.no_save,
        )
        reports.append(report)

    if args.track_mlflow:
        from backend.app.models.tracking import MLflowExperimentTracker

        tracker = MLflowExperimentTracker(
            settings=settings,
            tracking_uri=args.mlflow_tracking_uri,
            artifact_dir=args.mlflow_artifact_dir,
        )
        for report in reports:
            tracker.track_source_report(report)

    if args.json:
        print(json.dumps([r.to_dict() for r in reports], indent=2))
    else:
        for report in reports:
            print_training_report(report)

    if args.require_sufficient and any(not r.is_dataset_sufficient for r in reports):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
