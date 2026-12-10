"""MLflow experiment tracking integration for AirPulse Milestone 6."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
import json
import logging
import os
import tempfile
import time
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from mlflow.entities import Metric, Param  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402
import pandas as pd

from backend.app.config import Settings, get_settings
from backend.app.models.artifacts import ModelArtifactStore
from backend.app.models.data import VALID_SOURCE_TYPES, validate_source_type
from backend.app.models.trainer import (
    ForecastTrainingPipeline,
    SourceTrainingReport,
    TrainedModelOutcome,
    TrainingConfig,
)

logger = logging.getLogger(__name__)

_MAX_PARAM_LEN = 480


@dataclass
class TrackedRunSummary:
    """Summary of one MLflow run logged for an AirPulse model outcome."""

    experiment_id: str
    experiment_name: str
    run_id: str
    source_type: str
    model_name: str
    status: str
    model_version: str | None
    artifact_uri: str | None
    logged_metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "experiment_name": self.experiment_name,
            "run_id": self.run_id,
            "source_type": self.source_type,
            "model_name": self.model_name,
            "status": self.status,
            "model_version": self.model_version,
            "artifact_uri": self.artifact_uri,
            "logged_metrics": self.logged_metrics,
        }


@dataclass
class SourceTrackingSummary:
    """Collection of MLflow runs logged for one isolated source_type report."""

    source_type: str
    experiment_id: str
    experiment_name: str
    tracking_uri: str
    report_status: str
    runs: list[TrackedRunSummary] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_type": self.source_type,
            "experiment_id": self.experiment_id,
            "experiment_name": self.experiment_name,
            "tracking_uri": self.tracking_uri,
            "report_status": self.report_status,
            "runs": [run.to_dict() for run in self.runs],
        }


def resolve_tracking_uri(raw_uri: str | None) -> str:
    """Normalize local SQLite or file tracking URIs cleanly across platforms."""
    uri = (raw_uri or "sqlite:///mlflow/mlflow.db").strip()
    if uri.startswith("sqlite:///"):
        db_part = uri[len("sqlite:///") :]
        # Leave explicit memory or already-anchored POSIX URIs intact, ensure parent dir for local files
        if db_part and db_part != ":memory:":
            db_path = Path(db_part)
            if not db_path.is_absolute():
                db_path = Path.cwd() / db_path
            db_path.parent.mkdir(parents=True, exist_ok=True)
            return f"sqlite:///{db_path.resolve().as_posix()}"
        return uri
    if "://" not in uri:
        path = Path(uri).resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path.as_uri()
    return uri


def experiment_name_for_source(
    source_type: str,
    *,
    prefix: str = "airpulse_pm25_3h",
) -> str:
    """Build deterministic MLflow experiment name strictly scoped to one source_type."""
    validated = validate_source_type(source_type)
    cleaned_prefix = str(prefix or "airpulse_pm25_3h").strip().rstrip("_")
    return f"{cleaned_prefix}_{validated}"


def _truncate_param(value: Any) -> str:
    text = str(value)
    if len(text) <= _MAX_PARAM_LEN:
        return text
    return text[: _MAX_PARAM_LEN - 3] + "..."


def _flatten_params(mapping: dict[str, Any]) -> list[Param]:
    params: list[Param] = []
    for key, val in mapping.items():
        if val is None:
            continue
        if isinstance(val, (list, tuple)):
            rendered = ",".join(str(v) for v in val)
        else:
            rendered = str(val)
        params.append(Param(key=str(key), value=_truncate_param(rendered)))
    return params


def _extract_numeric_metrics(
    report: SourceTrainingReport,
    outcome: TrainedModelOutcome,
) -> dict[str, float]:
    """Collect verified numeric metrics only; never fabricate evaluation scores."""
    metrics: dict[str, float] = {
        "dataset_total_input_rows": float(report.data_summary.total_input_rows),
        "dataset_source_filtered_rows": float(report.data_summary.source_filtered_rows),
        "dataset_eligible_rows": float(report.data_summary.eligible_rows),
        "dataset_distinct_hours": float(report.data_summary.distinct_timestamps),
        "dataset_zones_count": float(len(report.data_summary.zones_present)),
    }
    if report.split_summary is not None:
        metrics["split_train_rows"] = float(len(report.split_summary.train_df))
        metrics["split_val_rows"] = float(len(report.split_summary.val_df))
        metrics["split_test_rows"] = float(len(report.split_summary.test_df))
        metrics["split_embargo_hours"] = float(report.split_summary.embargo_hours)

    if outcome.training_duration_seconds is not None:
        metrics["training_duration_seconds"] = float(outcome.training_duration_seconds)

    if outcome.status == "trained":
        for split_prefix, metric_block in (
            ("val", outcome.validation_metrics),
            ("test", outcome.test_metrics),
        ):
            if not metric_block:
                continue
            for metric_key in (
                "mae",
                "rmse",
                "r2",
                "sample_count",
                "mae_delta_vs_persistence",
                "rmse_delta_vs_persistence",
            ):
                val = metric_block.get(metric_key)
                if val is not None:
                    metrics[f"{split_prefix}_{metric_key}"] = float(val)
    return metrics


class MLflowExperimentTracker:
    """Logs M5 AirPulse training reports, models, and datasets into local MLflow."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        tracking_uri: str | None = None,
        artifact_dir: str | Path | None = None,
        experiment_prefix: str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.tracking_uri = resolve_tracking_uri(
            tracking_uri or self.settings.mlflow_tracking_uri
        )
        self.artifact_dir = Path(artifact_dir or self.settings.mlflow_artifact_dir).resolve()
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.experiment_prefix = experiment_prefix or self.settings.mlflow_experiment_prefix
        self.client = MlflowClient(tracking_uri=self.tracking_uri)

    def ensure_experiment(self, source_type: str) -> tuple[str, str]:
        """Return `(experiment_id, experiment_name)` for the requested source_type."""
        exp_name = experiment_name_for_source(source_type, prefix=self.experiment_prefix)
        existing = self.client.get_experiment_by_name(exp_name)
        if existing is not None:
            if existing.lifecycle_stage == "deleted":
                self.client.restore_experiment(existing.experiment_id)
            return existing.experiment_id, exp_name

        exp_artifact_dir = (self.artifact_dir / exp_name).resolve()
        exp_artifact_dir.mkdir(parents=True, exist_ok=True)
        exp_id = self.client.create_experiment(
            name=exp_name,
            artifact_location=exp_artifact_dir.as_uri(),
        )
        return exp_id, exp_name

    def track_source_report(
        self,
        report: SourceTrainingReport,
    ) -> SourceTrackingSummary:
        """Log one MLflow run per model in `report`, enforcing source isolation."""
        validated_source = validate_source_type(report.source_type)
        exp_id, exp_name = self.ensure_experiment(validated_source)
        tracked_runs: list[TrackedRunSummary] = []

        for model_name, outcome in report.models.items():
            run_name = f"{model_name}_{validated_source}_{report.status}"
            created_run = self.client.create_run(
                experiment_id=exp_id,
                run_name=run_name,
                tags={
                    "airpulse.source_type": validated_source,
                    "airpulse.model_name": model_name,
                    "airpulse.report_status": report.status,
                    "airpulse.model_status": outcome.status,
                    "airpulse.is_dataset_sufficient": str(report.is_dataset_sufficient).lower(),
                    "airpulse.production_ready": "false",
                },
            )
            run_id = created_run.info.run_id
            run_failed = False
            try:
                if outcome.model_version:
                    self.client.set_tag(run_id, "airpulse.model_version", outcome.model_version)

                model_cfg = (
                    outcome.artifact.metadata.get("model_config", {})
                    if outcome.artifact is not None
                    else {}
                )
                raw_params: dict[str, Any] = {
                    "experiment_name": exp_name,
                    "model_name": model_name,
                    "source_type": validated_source,
                    "run_status": outcome.status,
                    "report_status": report.status,
                    "horizon_hours": report.data_summary.horizon_hours,
                    "training_timestamp_utc": report.training_timestamp_utc,
                    "total_input_rows": report.data_summary.total_input_rows,
                    "source_filtered_rows": report.data_summary.source_filtered_rows,
                    "training_dataset_size": (
                        len(report.split_summary.train_df)
                        if report.split_summary is not None
                        else 0
                    ),
                    "eligible_rows": report.data_summary.eligible_rows,
                    "distinct_hours": report.data_summary.distinct_timestamps,
                    "zones_present": report.data_summary.zones_present,
                    "aq_sources_present": report.data_summary.aq_sources_present,
                    "data_time_range_start_utc": report.data_summary.time_range_start_utc,
                    "data_time_range_end_utc": report.data_summary.time_range_end_utc,
                    "feature_count": len(report.feature_columns),
                    "feature_columns": report.feature_columns,
                    "is_dataset_sufficient": report.is_dataset_sufficient,
                    "model_version": outcome.model_version,
                    "artifact_dir": (
                        str(outcome.artifact.artifact_dir) if outcome.artifact else None
                    ),
                }
                for cfg_key, cfg_val in model_cfg.items():
                    raw_params[f"model_{cfg_key}"] = cfg_val

                numeric_metrics = _extract_numeric_metrics(report, outcome)
                now_ms = int(time.time() * 1000)
                self.client.log_batch(
                    run_id=run_id,
                    params=_flatten_params(raw_params),
                    metrics=[
                        Metric(key=k, value=v, timestamp=now_ms, step=0)
                        for k, v in numeric_metrics.items()
                    ],
                )

                # Always log full structured report JSON as an MLflow artifact
                summary_payload = {
                    "experiment_name": exp_name,
                    "source_type": validated_source,
                    "model_name": model_name,
                    "report_status": report.status,
                    "is_dataset_sufficient": report.is_dataset_sufficient,
                    "sufficiency_warnings": report.sufficiency_warnings,
                    "feature_columns": report.feature_columns,
                    "data_summary": report.data_summary.to_dict(),
                    "split_summary": report.split_summary.to_dict() if report.split_summary else None,
                    "outcome": outcome.to_dict(),
                }
                with tempfile.TemporaryDirectory() as tmp_dir:
                    summary_path = Path(tmp_dir) / "training_summary.json"
                    summary_path.write_text(
                        json.dumps(summary_payload, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    self.client.log_artifact(run_id, str(summary_path), artifact_path="reports")

                # Preserve and mirror M5 joblib + metadata artifacts into MLflow
                if outcome.artifact is not None and outcome.artifact.artifact_dir.exists():
                    self.client.log_artifacts(
                        run_id,
                        str(outcome.artifact.artifact_dir),
                        artifact_path="model_artifact",
                    )

                final_status = "FINISHED"
            except Exception:
                run_failed = True
                final_status = "FAILED"
                raise
            finally:
                if not run_failed:
                    self.client.set_terminated(run_id, status=final_status)
                else:
                    try:
                        self.client.set_terminated(run_id, status="FAILED")
                    except Exception:
                        pass

            run_info = self.client.get_run(run_id).info
            tracked_runs.append(
                TrackedRunSummary(
                    experiment_id=exp_id,
                    experiment_name=exp_name,
                    run_id=run_id,
                    source_type=validated_source,
                    model_name=model_name,
                    status=outcome.status,
                    model_version=outcome.model_version,
                    artifact_uri=run_info.artifact_uri,
                    logged_metrics=numeric_metrics,
                )
            )

        return SourceTrackingSummary(
            source_type=validated_source,
            experiment_id=exp_id,
            experiment_name=exp_name,
            tracking_uri=self.tracking_uri,
            report_status=report.status,
            runs=tracked_runs,
        )

    def run_and_track(
        self,
        df: pd.DataFrame,
        *,
        source_type: str,
        model_names: Sequence[str] | None = None,
        training_config: TrainingConfig | None = None,
        models_dir: str | Path | None = None,
        save_artifacts: bool = True,
    ) -> tuple[SourceTrainingReport, SourceTrackingSummary]:
        """Execute M5 training/evaluation for one source_type and log runs to MLflow."""
        store = ModelArtifactStore(models_dir or self.settings.model_artifacts_dir)
        pipeline = ForecastTrainingPipeline(settings=self.settings, artifact_store=store)
        report = pipeline.train_for_source_type(
            df,
            source_type=source_type,
            model_names=model_names,
            config=training_config,
            save_artifacts=save_artifacts,
        )
        tracking_summary = self.track_source_report(report)
        return report, tracking_summary

    def list_experiments(self) -> list[dict[str, Any]]:
        """List active MLflow experiments configured in the tracking store."""
        experiments = self.client.search_experiments()
        return [
            {
                "experiment_id": exp.experiment_id,
                "name": exp.name,
                "artifact_location": exp.artifact_location,
                "lifecycle_stage": exp.lifecycle_stage,
            }
            for exp in sorted(experiments, key=lambda item: item.name)
        ]

    def list_runs(
        self,
        *,
        source_type: str | None = None,
        experiment_name: str | None = None,
        max_results: int = 20,
    ) -> list[dict[str, Any]]:
        """Return recent MLflow runs ordered newest first."""
        experiment_ids: list[str] = []
        if experiment_name is not None:
            exp = self.client.get_experiment_by_name(experiment_name)
            if exp is None:
                return []
            experiment_ids.append(exp.experiment_id)
        elif source_type is not None:
            exp = self.client.get_experiment_by_name(
                experiment_name_for_source(source_type, prefix=self.experiment_prefix)
            )
            if exp is None:
                return []
            experiment_ids.append(exp.experiment_id)
        else:
            for exp in self.client.search_experiments():
                experiment_ids.append(exp.experiment_id)

        if not experiment_ids:
            return []

        exp_names = {
            exp.experiment_id: exp.name for exp in self.client.search_experiments()
        }
        runs = self.client.search_runs(
            experiment_ids=experiment_ids,
            order_by=["attributes.start_time DESC"],
            max_results=max_results,
        )
        return [
            {
                "run_id": run.info.run_id,
                "experiment_name": exp_names.get(run.info.experiment_id, run.info.experiment_id),
                "run_name": run.info.run_name,
                "status": run.info.status,
                "model_name": run.data.params.get("model_name"),
                "source_type": run.data.params.get("source_type"),
                "run_status": run.data.params.get("run_status"),
                "model_version": run.data.params.get("model_version"),
                "metrics": dict(run.data.metrics),
                "artifact_uri": run.info.artifact_uri,
            }
            for run in runs
        ]
