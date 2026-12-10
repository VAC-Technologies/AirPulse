"""CLI runner for AirPulse Milestone 6 MLflow experiment tracking.

Examples:
    python scripts/track_experiments.py run --source-type all --from-db --no-save
    python scripts/track_experiments.py experiments
    python scripts/track_experiments.py runs --source-type ground_observation --limit 10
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
from backend.app.models.estimators import SUPPORTED_MODEL_NAMES  # noqa: E402
from backend.app.models.tracking import (  # noqa: E402
    MLflowExperimentTracker,
    SourceTrackingSummary,
)
from backend.app.models.trainer import TrainingConfig  # noqa: E402


def _add_tracking_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--tracking-uri",
        default=None,
        help="MLflow tracking URI (default: MLFLOW_TRACKING_URI=sqlite:///mlflow/mlflow.db).",
    )
    parser.add_argument(
        "--artifact-dir",
        default=None,
        help="Root directory for MLflow run artifacts (default: MLFLOW_ARTIFACT_DIR=mlflow/artifacts).",
    )
    parser.add_argument(
        "--experiment-prefix",
        default=None,
        help="Prefix for source-isolated experiments (default: MLFLOW_EXPERIMENT_PREFIX=airpulse_pm25_3h).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output structured JSON to stdout.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG logging.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI parser with subcommands for running and inspecting MLflow experiments."""
    parser = argparse.ArgumentParser(
        description="Run and inspect AirPulse Milestone 6 MLflow forecasting experiments.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run",
        help="Train/audit M5 models per source_type and log runs to MLflow.",
    )
    run_parser.add_argument(
        "--source-type",
        action="append",
        choices=[*VALID_SOURCE_TYPES, "all"],
        help="Source classification(s) to evaluate and log independently (default: all).",
    )
    run_parser.add_argument(
        "--model",
        action="append",
        choices=[*SUPPORTED_MODEL_NAMES, "all"],
        help="Model(s) to run and track (default: all).",
    )
    input_group = run_parser.add_mutually_exclusive_group()
    input_group.add_argument(
        "--input-csv",
        default=None,
        help="Path to M4 feature CSV (default: <FEATURES_OUTPUT_DIR>/pm25_<horizon>h_features.csv).",
    )
    input_group.add_argument(
        "--from-db",
        action="store_true",
        help="Build M4 features read-only from Gold database tables without modifying files.",
    )
    run_parser.add_argument(
        "--models-dir",
        default=None,
        help="Directory for saved joblib model artifacts (default: MODEL_ARTIFACTS_DIR=models).",
    )
    run_parser.add_argument(
        "--horizon-hours",
        type=int,
        default=None,
        help="Forecast target horizon in hours (default: FORECAST_HORIZON_HOURS=3).",
    )
    run_parser.add_argument(
        "--embargo-hours",
        type=int,
        default=None,
        help="Minimum chronological split embargo in hours (default: FORECAST_EMBARGO_HOURS=3).",
    )
    run_parser.add_argument(
        "--min-sufficient-hours",
        type=int,
        default=None,
        help="Minimum distinct hours required before reporting valid evaluation metrics (default: 72).",
    )
    run_parser.add_argument(
        "--min-r2-samples",
        type=int,
        default=None,
        help="Minimum split samples required to compute R^2 (default: 30).",
    )
    run_parser.add_argument(
        "--allow-insufficient-data",
        action="store_true",
        help="Fit models even when history fails sufficiency checks (tagged insufficient).",
    )
    run_parser.add_argument(
        "--require-sufficient",
        action="store_true",
        help="Exit with code 2 if any source_type fails data sufficiency checks.",
    )
    run_parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not persist joblib files in MODEL_ARTIFACTS_DIR.",
    )
    _add_tracking_options(run_parser)

    exp_parser = subparsers.add_parser(
        "experiments",
        help="List available MLflow experiments in the tracking store.",
    )
    _add_tracking_options(exp_parser)

    runs_parser = subparsers.add_parser(
        "runs",
        help="Display recent MLflow experiment runs.",
    )
    runs_parser.add_argument(
        "--source-type",
        default=None,
        choices=list(VALID_SOURCE_TYPES),
        help="Filter runs by source_type experiment.",
    )
    runs_parser.add_argument(
        "--experiment",
        default=None,
        help="Explicit MLflow experiment name to query.",
    )
    runs_parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Maximum recent runs to display (default: 20).",
    )
    _add_tracking_options(runs_parser)

    return parser


def _normalize_choices(values: Sequence[str] | None, defaults: tuple[str, ...]) -> tuple[str, ...]:
    if not values or "all" in values:
        return defaults
    deduped: list[str] = []
    for item in values:
        if item not in deduped:
            deduped.append(item)
    return tuple(deduped)


def _print_tracking_summary(summary: SourceTrackingSummary) -> None:
    print(
        f"=== MLflow Experiment [{summary.experiment_name}] | "
        f"source_type={summary.source_type} | status={summary.report_status} ==="
    )
    print(f"  Tracking URI: {summary.tracking_uri}")
    for run in summary.runs:
        mae = run.logged_metrics.get("test_mae")
        rmse = run.logged_metrics.get("test_rmse")
        metric_str = (
            f"test_MAE={mae:.4f} test_RMSE={rmse:.4f}"
            if mae is not None and rmse is not None
            else "eval_metrics=withheld"
        )
        print(
            f"  Run {run.run_id[:8]} | model={run.model_name} | "
            f"status={run.status} | {metric_str}"
        )


def main(
    argv: Sequence[str] | None = None,
    *,
    feature_pipeline: FeatureEngineeringPipeline | None = None,
    tracker: MLflowExperimentTracker | None = None,
) -> int:
    """CLI entrypoint for AirPulse M6 MLflow experiment tracking."""
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )

    settings = get_settings()
    active_tracker = tracker or MLflowExperimentTracker(
        settings=settings,
        tracking_uri=args.tracking_uri,
        artifact_dir=args.artifact_dir,
        experiment_prefix=args.experiment_prefix,
    )

    if args.command == "experiments":
        experiments = active_tracker.list_experiments()
        if args.json:
            print(json.dumps(experiments, indent=2))
        elif not experiments:
            print("No MLflow experiments found.")
        else:
            print(f"MLflow Experiments ({len(experiments)}):")
            for exp in experiments:
                print(
                    f"  [{exp['experiment_id']}] {exp['name']} "
                    f"(stage={exp['lifecycle_stage']}, artifacts={exp['artifact_location']})"
                )
        return 0

    if args.command == "runs":
        if args.limit <= 0:
            parser.error("--limit must be positive.")
        runs = active_tracker.list_runs(
            source_type=args.source_type,
            experiment_name=args.experiment,
            max_results=args.limit,
        )
        if args.json:
            print(json.dumps(runs, indent=2))
        elif not runs:
            print("No MLflow runs found.")
        else:
            print(f"Recent MLflow Runs ({len(runs)}):")
            for run in runs:
                metrics = run["metrics"]
                test_mae = metrics.get("test_mae")
                test_rmse = metrics.get("test_rmse")
                metrics_text = (
                    f"test_MAE={test_mae:.4f} test_RMSE={test_rmse:.4f}"
                    if test_mae is not None and test_rmse is not None
                    else f"eligible_rows={int(metrics.get('dataset_eligible_rows', 0))}"
                )
                print(
                    f"  {run['run_id'][:8]} | exp={run['experiment_name']} | "
                    f"model={run['model_name']} | status={run['run_status']} | {metrics_text}"
                )
        return 0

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

    min_sufficient = (
        args.min_sufficient_hours
        if args.min_sufficient_hours is not None
        else settings.forecast_min_sufficient_hours
    )
    min_r2 = (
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

    cfg = TrainingConfig(
        horizon_hours=horizon,
        embargo_hours=embargo,
        random_seed=settings.forecast_random_seed,
        min_sufficient_hours=min_sufficient,
        min_r2_samples=min_r2,
        allow_insufficient_data=bool(args.allow_insufficient_data),
    )

    reports = []
    tracking_summaries: list[SourceTrackingSummary] = []
    for source_type in source_types:
        report, tracking_summary = active_tracker.run_and_track(
            df,
            source_type=source_type,
            model_names=model_names,
            training_config=cfg,
            models_dir=args.models_dir or settings.model_artifacts_dir,
            save_artifacts=not args.no_save,
        )
        reports.append(report)
        tracking_summaries.append(tracking_summary)

    if args.json:
        print(
            json.dumps(
                [
                    {
                        "training_report": r.to_dict(),
                        "mlflow_tracking": s.to_dict(),
                    }
                    for r, s in zip(reports, tracking_summaries)
                ],
                indent=2,
            )
        )
    else:
        for summary in tracking_summaries:
            _print_tracking_summary(summary)

    if args.require_sufficient and any(not r.is_dataset_sufficient for r in reports):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
