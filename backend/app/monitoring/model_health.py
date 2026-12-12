"""Model artifact availability, compatibility, and eligibility monitoring."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from backend.app.models.artifacts import (
    ModelArtifactError,
    ModelArtifactStore,
    ModelNotFoundError,
)
from backend.app.models.data import validate_source_type
from backend.app.models.estimators import SUPPORTED_MODEL_NAMES
from backend.app.models.evaluation import assess_artifact_from_store


@dataclass
class SingleModelHealth:
    """Health report for one saved model line under `(source_type, model_name)`."""

    model_name: str
    source_type: str
    status: str  # healthy | unvalidated_artifact | unhealthy | missing
    artifact_available: bool
    metadata_valid: bool
    load_succeeded: bool
    source_type_compatible: bool
    feature_compatible: bool
    production_eligible: bool
    degradation_status: str
    model_version: str | None = None
    training_timestamp_utc: str | None = None
    is_dataset_sufficient: bool = False
    has_valid_evaluation: bool = False
    missing_expected_features: list[str] = field(default_factory=list)
    test_metrics: dict[str, Any] | None = None
    validation_metrics: dict[str, Any] | None = None
    quality_status: str = "missing"
    pilot_eligible: bool = False
    quality_reasons: list[str] = field(default_factory=list)
    zones_trained: list[str] = field(default_factory=list)
    uncovered_zones: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "source_type": self.source_type,
            "status": self.status,
            "artifact_available": self.artifact_available,
            "metadata_valid": self.metadata_valid,
            "load_succeeded": self.load_succeeded,
            "source_type_compatible": self.source_type_compatible,
            "feature_compatible": self.feature_compatible,
            "production_eligible": self.production_eligible,
            "pilot_eligible": self.pilot_eligible,
            "quality_status": self.quality_status,
            "quality_reasons": self.quality_reasons,
            "zones_trained": self.zones_trained,
            "uncovered_zones": self.uncovered_zones,
            "degradation_status": self.degradation_status,
            "model_version": self.model_version,
            "training_timestamp_utc": self.training_timestamp_utc,
            "is_dataset_sufficient": self.is_dataset_sufficient,
            "has_valid_evaluation": self.has_valid_evaluation,
            "missing_expected_features": self.missing_expected_features,
            "validation_metrics": self.validation_metrics,
            "test_metrics": self.test_metrics,
            "warnings": self.warnings,
            "errors": self.errors,
        }


@dataclass
class ModelHealthSummary:
    """Aggregated model artifact and deployment readiness health for one source type."""

    source_type: str
    status: str  # healthy | unvalidated_artifacts | warning | critical | no_artifacts
    models_dir: str
    available_model_count: int
    production_eligible_count: int
    unhealthy_model_count: int
    degradation_status: str
    models: dict[str, SingleModelHealth] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_type": self.source_type,
            "status": self.status,
            "models_dir": self.models_dir,
            "available_model_count": self.available_model_count,
            "production_eligible_count": self.production_eligible_count,
            "unhealthy_model_count": self.unhealthy_model_count,
            "degradation_status": self.degradation_status,
            "models": {k: v.to_dict() for k, v in self.models.items()},
            "warnings": self.warnings,
            "errors": self.errors,
        }


def evaluate_model_health(
    *,
    source_type: str,
    models_dir: str | Path = "models",
    model_names: Sequence[str] | None = None,
    input_df: pd.DataFrame | None = None,
) -> ModelHealthSummary:
    """Check artifact availability, loadability, schema compatibility, and readiness."""
    resolved_source_type = validate_source_type(source_type)
    resolved_models_dir = Path(models_dir)
    store = ModelArtifactStore(resolved_models_dir)
    targets = tuple(model_names) if model_names else SUPPORTED_MODEL_NAMES

    input_cols: set[str] | None = set(input_df.columns) if input_df is not None and not input_df.empty else None
    per_model: dict[str, SingleModelHealth] = {}
    warnings: list[str] = []
    errors: list[str] = []

    available_count = 0
    eligible_count = 0
    benchmark_count = 0
    unhealthy_count = 0

    for model_name in targets:
        try:
            loaded = store.load_artifact(
                source_type=resolved_source_type,
                model_name=model_name,
                version="latest",
            )
        except ModelNotFoundError:
            per_model[model_name] = SingleModelHealth(
                model_name=model_name,
                source_type=resolved_source_type,
                status="missing",
                artifact_available=False,
                metadata_valid=False,
                load_succeeded=False,
                source_type_compatible=False,
                feature_compatible=False,
                production_eligible=False,
                degradation_status="undetermined_no_artifact",
                warnings=[
                    f"No saved artifact found for ({resolved_source_type}, {model_name})."
                ],
            )
            continue
        except ModelArtifactError as exc:
            unhealthy_count += 1
            msg = f"Failed to load artifact ({resolved_source_type}, {model_name}): {exc}"
            errors.append(msg)
            per_model[model_name] = SingleModelHealth(
                model_name=model_name,
                source_type=resolved_source_type,
                status="unhealthy",
                artifact_available=True,
                metadata_valid=False,
                load_succeeded=False,
                source_type_compatible=False,
                feature_compatible=False,
                production_eligible=False,
                degradation_status="undetermined_corrupt_artifact",
                errors=[msg],
            )
            continue

        available_count += 1
        meta = loaded.metadata
        m_warnings: list[str] = []
        m_errors: list[str] = []

        source_compat = meta.get("source_type") == resolved_source_type
        if not source_compat:
            m_errors.append(
                f"Metadata source_type={meta.get('source_type')!r} conflicts with {resolved_source_type!r}."
            )

        expected_features = list(meta.get("feature_columns") or [])
        missing_features: list[str] = []
        feature_compat = True
        if not expected_features:
            feature_compat = False
            m_errors.append("Artifact metadata lists no feature_columns.")
        elif input_cols is not None:
            missing_features = [col for col in expected_features if col not in input_cols]
            if "pm2_5_current" in missing_features or (
                "zone_id" in expected_features and "zone_id" in missing_features
            ):
                feature_compat = False
                m_errors.append(
                    f"Input data lacks required model features: {missing_features}."
                )
            elif missing_features:
                m_warnings.append(
                    f"Current input frame lacks optional features {missing_features}; imputer fallback required."
                )

        has_predict = hasattr(loaded.estimator, "predict")
        if not has_predict:
            m_errors.append("Loaded model object does not implement .predict().")

        is_sufficient = bool(meta.get("is_dataset_sufficient", False))
        eval_block = meta.get("evaluation_metrics") or {}
        val_metrics = eval_block.get("validation")
        test_metrics = eval_block.get("test")
        has_valid_eval = bool(
            isinstance(test_metrics, dict)
            and test_metrics.get("mae") is not None
            and test_metrics.get("rmse") is not None
        )

        quality = assess_artifact_from_store(
            store,
            source_type=resolved_source_type,
            model_name=model_name,
            metadata=meta,
        )
        for reason in quality.reasons:
            if reason not in m_warnings:
                m_warnings.append(reason)
        for qw in quality.warnings:
            if qw not in m_warnings:
                m_warnings.append(qw)

        is_compatible = bool(has_predict and source_compat and feature_compat)
        production_eligible = bool(is_compatible and quality.production_eligible)
        pilot_eligible = bool(is_compatible and quality.pilot_eligible)

        if not is_compatible:
            m_status = "unhealthy"
            unhealthy_count += 1
            errors.extend(m_errors)
        elif production_eligible:
            m_status = "healthy"
            eligible_count += 1
        elif quality.quality_status == "early_pilot":
            m_status = "early_pilot"
            warnings.extend(m_warnings)
        elif quality.quality_status == "benchmark_only":
            m_status = "benchmark_only"
            benchmark_count += 1
        else:
            m_status = "unvalidated_artifact"
            warnings.extend(m_warnings)

        degradation_status = (
            "validated_baseline_available"
            if production_eligible
            else (
                "pilot_quality_validation_warnings"
                if pilot_eligible
                else "undetermined_insufficient_ground_truth"
            )
        )

        per_model[model_name] = SingleModelHealth(
            model_name=model_name,
            source_type=resolved_source_type,
            status=m_status,
            artifact_available=True,
            metadata_valid=True,
            load_succeeded=has_predict,
            source_type_compatible=source_compat,
            feature_compatible=feature_compat,
            production_eligible=production_eligible,
            pilot_eligible=pilot_eligible,
            quality_status=quality.quality_status,
            quality_reasons=quality.reasons,
            zones_trained=quality.zones_trained,
            uncovered_zones=quality.uncovered_zones,
            degradation_status=degradation_status,
            model_version=loaded.model_version,
            training_timestamp_utc=meta.get("training_timestamp_utc"),
            is_dataset_sufficient=is_sufficient,
            has_valid_evaluation=has_valid_eval,
            missing_expected_features=missing_features,
            validation_metrics=val_metrics if isinstance(val_metrics, dict) else None,
            test_metrics=test_metrics if isinstance(test_metrics, dict) else None,
            warnings=m_warnings,
            errors=m_errors,
        )

    if unhealthy_count > 0:
        summary_status = "critical"
    elif available_count == 0:
        summary_status = "no_artifacts"
        warnings.append(f"No trained model artifacts exist yet for {resolved_source_type}.")
    elif eligible_count == 0:
        summary_status = "unvalidated_artifacts"
        if benchmark_count < available_count:
            warnings.append(
                f"{available_count} artifact(s) exist for {resolved_source_type}, but 0 are production-eligible."
            )
    elif (eligible_count + benchmark_count) < available_count:
        summary_status = "warning"
    else:
        summary_status = "healthy"

    overall_degradation = (
        "validated_baseline_available"
        if eligible_count > 0
        else "undetermined_insufficient_ground_truth"
    )

    return ModelHealthSummary(
        source_type=resolved_source_type,
        status=summary_status,
        models_dir=str(resolved_models_dir),
        available_model_count=available_count,
        production_eligible_count=eligible_count,
        unhealthy_model_count=unhealthy_count,
        degradation_status=overall_degradation,
        models=per_model,
        warnings=warnings,
        errors=errors,
    )
