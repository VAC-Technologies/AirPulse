"""End-to-end PM2.5 forecasting training and chronological evaluation pipeline."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

from backend.app.config import Settings, get_settings
from backend.app.models.artifacts import LoadedModelArtifact, ModelArtifactStore, generate_model_version
from backend.app.models.data import (
    DataPreparationSummary,
    InsufficientDataError,
    TimeSplitResult,
    chronological_train_val_test_split,
    prepare_forecasting_dataset,
    select_training_features,
    validate_source_type,
)
from backend.app.models.estimators import SUPPORTED_MODEL_NAMES, build_model_spec
from backend.app.models.evaluation import (
    assess_dataset_sufficiency,
    compute_regression_metrics,
    compute_zone_metrics,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration controlling M5 time-based splitting, sufficiency, and model fitting."""

    horizon_hours: int = 3
    embargo_hours: int = 3
    train_ratio: float = 0.6
    val_ratio: float = 0.2
    random_seed: int = 42
    min_sufficient_hours: int = 72
    min_partition_rows: int = 15
    min_r2_samples: int = 30
    min_linear_regression_rows: int = 10
    allow_insufficient_data: bool = False


@dataclass
class TrainedModelOutcome:
    """Result of training and evaluating one model for a single source type."""

    model_name: str
    status: str  # trained | skipped_insufficient_data | skipped_unsupported
    source_type: str
    model_version: str | None = None
    artifact: LoadedModelArtifact | None = None
    validation_metrics: dict[str, Any] | None = None
    test_metrics: dict[str, Any] | None = None
    validation_by_zone: dict[str, dict[str, Any]] = field(default_factory=dict)
    test_by_zone: dict[str, dict[str, Any]] = field(default_factory=dict)
    training_duration_seconds: float | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "status": self.status,
            "source_type": self.source_type,
            "model_version": self.model_version,
            "artifact_dir": str(self.artifact.artifact_dir) if self.artifact else None,
            "validation_metrics": self.validation_metrics,
            "test_metrics": self.test_metrics,
            "validation_by_zone": self.validation_by_zone,
            "test_by_zone": self.test_by_zone,
            "training_duration_seconds": self.training_duration_seconds,
            "notes": self.notes,
        }


@dataclass
class SourceTrainingReport:
    """Complete training and evaluation summary for one air-quality source type."""

    source_type: str
    status: str  # completed | preliminary_insufficient_data | insufficient_data
    training_timestamp_utc: str
    data_summary: DataPreparationSummary
    split_summary: TimeSplitResult | None
    is_dataset_sufficient: bool
    sufficiency_warnings: list[str]
    feature_columns: list[str]
    categorical_features: list[str]
    numeric_features: list[str]
    models: dict[str, TrainedModelOutcome] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_type": self.source_type,
            "status": self.status,
            "training_timestamp_utc": self.training_timestamp_utc,
            "data_summary": self.data_summary.to_dict(),
            "split_summary": self.split_summary.to_dict() if self.split_summary else None,
            "is_dataset_sufficient": self.is_dataset_sufficient,
            "sufficiency_warnings": self.sufficiency_warnings,
            "feature_columns": self.feature_columns,
            "categorical_features": self.categorical_features,
            "numeric_features": self.numeric_features,
            "models": {name: outcome.to_dict() for name, outcome in self.models.items()},
        }


def _attach_baseline_comparison(
    metrics: dict[str, Any] | None,
    baseline_metrics: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if metrics is None:
        return None
    enriched = dict(metrics)
    if baseline_metrics is not None:
        enriched["mae_delta_vs_persistence"] = round(
            enriched["mae"] - baseline_metrics["mae"], 4
        )
        enriched["rmse_delta_vs_persistence"] = round(
            enriched["rmse"] - baseline_metrics["rmse"], 4
        )
    return enriched


class ForecastTrainingPipeline:
    """Trains and evaluates isolated PM2.5 forecasting models per source type."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        artifact_store: ModelArtifactStore | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.artifact_store = artifact_store or ModelArtifactStore(
            self.settings.model_artifacts_dir
        )

    def train_for_source_type(
        self,
        df: pd.DataFrame,
        *,
        source_type: str,
        model_names: Sequence[str] | None = None,
        config: TrainingConfig | None = None,
        save_artifacts: bool = True,
    ) -> SourceTrainingReport:
        """Prepare data, split chronologically with embargo, train, evaluate, and persist models."""
        resolved_source_type = validate_source_type(source_type)
        cfg = config or TrainingConfig(
            horizon_hours=self.settings.forecast_horizon_hours,
            embargo_hours=max(
                self.settings.forecast_embargo_hours,
                self.settings.forecast_horizon_hours,
            ),
            random_seed=self.settings.forecast_random_seed,
            min_sufficient_hours=self.settings.forecast_min_sufficient_hours,
            min_r2_samples=self.settings.forecast_min_r2_samples,
        )
        requested_models = tuple(model_names) if model_names else SUPPORTED_MODEL_NAMES
        for name in requested_models:
            if name not in SUPPORTED_MODEL_NAMES:
                raise ValueError(
                    f"Unsupported model {name!r}; expected one of {SUPPORTED_MODEL_NAMES}."
                )

        trained_at = datetime.now(timezone.utc)
        trained_at_iso = trained_at.isoformat()

        cleaned_df, data_summary = prepare_forecasting_dataset(
            df,
            source_type=resolved_source_type,
            horizon_hours=cfg.horizon_hours,
        )

        if cleaned_df.empty:
            warnings = [
                *data_summary.warnings,
                f"No eligible rows after filtering and cleaning for source_type={resolved_source_type!r}.",
            ]
            return SourceTrainingReport(
                source_type=resolved_source_type,
                status="insufficient_data",
                training_timestamp_utc=trained_at_iso,
                data_summary=data_summary,
                split_summary=None,
                is_dataset_sufficient=False,
                sufficiency_warnings=warnings,
                feature_columns=[],
                categorical_features=[],
                numeric_features=[],
                models={
                    name: TrainedModelOutcome(
                        model_name=name,
                        status="skipped_insufficient_data",
                        source_type=resolved_source_type,
                        notes=list(warnings),
                    )
                    for name in requested_models
                },
            )

        try:
            split_result = chronological_train_val_test_split(
                cleaned_df,
                train_ratio=cfg.train_ratio,
                val_ratio=cfg.val_ratio,
                embargo_hours=cfg.embargo_hours,
                horizon_hours=cfg.horizon_hours,
            )
        except InsufficientDataError as exc:
            warnings = [*data_summary.warnings, str(exc)]
            return SourceTrainingReport(
                source_type=resolved_source_type,
                status="insufficient_data",
                training_timestamp_utc=trained_at_iso,
                data_summary=data_summary,
                split_summary=None,
                is_dataset_sufficient=False,
                sufficiency_warnings=warnings,
                feature_columns=[],
                categorical_features=[],
                numeric_features=[],
                models={
                    name: TrainedModelOutcome(
                        model_name=name,
                        status="skipped_insufficient_data",
                        source_type=resolved_source_type,
                        notes=list(warnings),
                    )
                    for name in requested_models
                },
            )

        is_sufficient, sufficiency_warnings = assess_dataset_sufficiency(
            distinct_hours=data_summary.distinct_timestamps,
            train_rows=len(split_result.train_df),
            val_rows=len(split_result.val_df),
            test_rows=len(split_result.test_df),
            min_sufficient_hours=cfg.min_sufficient_hours,
            min_partition_rows=cfg.min_partition_rows,
            min_r2_samples=cfg.min_r2_samples,
        )

        feature_columns, categorical_features, numeric_features = select_training_features(
            split_result.train_df,
            horizon_hours=cfg.horizon_hours,
        )

        if not is_sufficient and not cfg.allow_insufficient_data:
            combined_warnings = [*data_summary.warnings, *sufficiency_warnings]
            logger.warning(
                "Dataset insufficient for reliable evaluation (%s): %s",
                resolved_source_type,
                "; ".join(sufficiency_warnings),
            )
            return SourceTrainingReport(
                source_type=resolved_source_type,
                status="insufficient_data",
                training_timestamp_utc=trained_at_iso,
                data_summary=data_summary,
                split_summary=split_result,
                is_dataset_sufficient=False,
                sufficiency_warnings=combined_warnings,
                feature_columns=feature_columns,
                categorical_features=categorical_features,
                numeric_features=numeric_features,
                models={
                    name: TrainedModelOutcome(
                        model_name=name,
                        status="skipped_insufficient_data",
                        source_type=resolved_source_type,
                        notes=list(sufficiency_warnings),
                    )
                    for name in requested_models
                },
            )

        target_col = f"target_pm2_5_{cfg.horizon_hours}h"
        X_train = split_result.train_df[feature_columns].copy()
        y_train = split_result.train_df[target_col].to_numpy(dtype=np.float64)
        X_val = split_result.val_df[feature_columns].copy()
        y_val = split_result.val_df[target_col].to_numpy(dtype=np.float64)
        X_test = split_result.test_df[feature_columns].copy()
        y_test = split_result.test_df[target_col].to_numpy(dtype=np.float64)

        outcomes: dict[str, TrainedModelOutcome] = {}
        persistence_val_metrics: dict[str, Any] | None = None
        persistence_test_metrics: dict[str, Any] | None = None

        # Evaluate persistence first when requested so other models compare cleanly against it
        ordered_models = sorted(
            requested_models,
            key=lambda m: (0 if m == "persistence" else 1, requested_models.index(m)),
        )

        for model_name in ordered_models:
            notes: list[str] = []
            if not is_sufficient:
                notes.extend(sufficiency_warnings)

            if model_name == "linear_regression":
                min_lr = max(cfg.min_linear_regression_rows, len(numeric_features))
                if len(X_train) < min_lr:
                    notes.append(
                        f"LinearRegression skipped: train rows ({len(X_train)}) < minimum ({min_lr})."
                    )
                    outcomes[model_name] = TrainedModelOutcome(
                        model_name=model_name,
                        status="skipped_insufficient_data",
                        source_type=resolved_source_type,
                        notes=notes,
                    )
                    continue
                if float(np.var(y_train)) <= 1e-12:
                    notes.append("LinearRegression skipped: zero target variance in training split.")
                    outcomes[model_name] = TrainedModelOutcome(
                        model_name=model_name,
                        status="skipped_unsupported",
                        source_type=resolved_source_type,
                        notes=notes,
                    )
                    continue

            started_perf = time.perf_counter()
            spec = build_model_spec(
                model_name,
                categorical_features=categorical_features,
                numeric_features=numeric_features,
                random_seed=cfg.random_seed,
            )
            spec.estimator.fit(X_train, y_train)
            duration_seconds = round(time.perf_counter() - started_perf, 4)

            val_pred = np.asarray(spec.estimator.predict(X_val), dtype=np.float64)
            test_pred = np.asarray(spec.estimator.predict(X_test), dtype=np.float64)

            raw_val_metrics = compute_regression_metrics(
                y_val,
                val_pred,
                min_r2_samples=cfg.min_r2_samples,
            )
            raw_test_metrics = compute_regression_metrics(
                y_test,
                test_pred,
                min_r2_samples=cfg.min_r2_samples,
            )
            if model_name == "persistence":
                persistence_val_metrics = raw_val_metrics
                persistence_test_metrics = raw_test_metrics

            val_metrics = _attach_baseline_comparison(raw_val_metrics, persistence_val_metrics)
            test_metrics = _attach_baseline_comparison(raw_test_metrics, persistence_test_metrics)
            val_by_zone = compute_zone_metrics(
                split_result.val_df,
                y_val,
                val_pred,
                min_r2_samples=cfg.min_r2_samples,
            )
            test_by_zone = compute_zone_metrics(
                split_result.test_df,
                y_test,
                test_pred,
                min_r2_samples=cfg.min_r2_samples,
            )

            version = generate_model_version(trained_at)
            metadata: dict[str, Any] = {
                "model_name": model_name,
                "model_version": version,
                "source_type": resolved_source_type,
                "horizon_hours": cfg.horizon_hours,
                "training_timestamp_utc": trained_at_iso,
                "data_time_range": {
                    "start_utc": data_summary.time_range_start_utc,
                    "end_utc": data_summary.time_range_end_utc,
                },
                "split_summary": split_result.to_dict(),
                "dataset_row_counts": {
                    "total_input_rows": data_summary.total_input_rows,
                    "source_filtered_rows": data_summary.source_filtered_rows,
                    "eligible_rows": data_summary.eligible_rows,
                    "train_rows": int(len(X_train)),
                    "validation_rows": int(len(X_val)),
                    "test_rows": int(len(X_test)),
                },
                "zones_trained": data_summary.zones_present,
                "aq_sources_trained": data_summary.aq_sources_present,
                "aq_units_trained": data_summary.aq_units_present,
                "feature_columns": feature_columns,
                "categorical_features": categorical_features,
                "numeric_features": numeric_features,
                "model_config": spec.config,
                "training_duration_seconds": duration_seconds,
                "is_dataset_sufficient": is_sufficient,
                "sufficiency_warnings": sufficiency_warnings,
                "evaluation_metrics": {
                    "validation": val_metrics,
                    "test": test_metrics,
                    "validation_by_zone": val_by_zone,
                    "test_by_zone": test_by_zone,
                },
                "notes": notes,
            }

            saved_artifact: LoadedModelArtifact | None = None
            if save_artifacts:
                saved_artifact = self.artifact_store.save_artifact(
                    estimator=spec.estimator,
                    metadata=metadata,
                    source_type=resolved_source_type,
                    model_name=model_name,
                    version=version,
                )

            outcomes[model_name] = TrainedModelOutcome(
                model_name=model_name,
                status="trained",
                source_type=resolved_source_type,
                model_version=version,
                artifact=saved_artifact,
                validation_metrics=val_metrics,
                test_metrics=test_metrics,
                validation_by_zone=val_by_zone,
                test_by_zone=test_by_zone,
                training_duration_seconds=duration_seconds,
                notes=notes,
            )

        # Preserve caller's requested dictionary order
        ordered_outcomes = {name: outcomes[name] for name in requested_models}
        overall_status = "completed" if is_sufficient else "preliminary_insufficient_data"
        return SourceTrainingReport(
            source_type=resolved_source_type,
            status=overall_status,
            training_timestamp_utc=trained_at_iso,
            data_summary=data_summary,
            split_summary=split_result,
            is_dataset_sufficient=is_sufficient,
            sufficiency_warnings=[*data_summary.warnings, *sufficiency_warnings],
            feature_columns=feature_columns,
            categorical_features=categorical_features,
            numeric_features=numeric_features,
            models=ordered_outcomes,
        )
