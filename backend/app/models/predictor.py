"""Reusable 3-hour PM2.5 prediction interface for backend, dashboard, and batch use."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.app.config import Settings, get_settings
from backend.app.models.artifacts import LoadedModelArtifact, ModelArtifactStore
from backend.app.models.data import VALID_SOURCE_TYPES


class PredictionError(RuntimeError):
    """Base error raised by the PM2.5 forecasting prediction interface."""


class InvalidFeatureInputError(PredictionError, ValueError):
    """Raised when required prediction features are missing or invalid."""


class SourceTypeMismatchError(PredictionError, ValueError):
    """Raised when input row source_type conflicts with loaded model provenance."""


@dataclass
class PredictionResult:
    """Structured PM2.5 forecast output with provenance and model metadata."""

    zone_id: str
    origin_timestamp_utc: str
    prediction_timestamp_utc: str
    horizon_hours: int
    source_type: str
    predicted_pm2_5: float
    unit: str
    model_name: str
    model_version: str
    artifact_dir: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize prediction output into JSON-safe dictionary."""
        return {
            "zone_id": self.zone_id,
            "origin_timestamp_utc": self.origin_timestamp_utc,
            "prediction_timestamp_utc": self.prediction_timestamp_utc,
            "horizon_hours": self.horizon_hours,
            "source_type": self.source_type,
            "predicted_pm2_5": self.predicted_pm2_5,
            "unit": self.unit,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "artifact_dir": self.artifact_dir,
            "metadata": self.metadata,
        }


def _is_missing_scalar(val: Any) -> bool:
    if val is None:
        return True
    try:
        res = pd.isna(val)
        return bool(res) if isinstance(res, (bool, np.bool_)) else False
    except (TypeError, ValueError):
        return False


def _parse_utc_datetime(raw_ts: Any) -> datetime:
    if _is_missing_scalar(raw_ts):
        raise InvalidFeatureInputError("Missing required 'timestamp_utc' for prediction.")
    parsed = pd.to_datetime(raw_ts, utc=True, errors="coerce")
    if pd.isna(parsed):
        raise InvalidFeatureInputError(f"Invalid 'timestamp_utc' value: {raw_ts!r}.")
    dt = parsed.to_pydatetime()
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class PM25Predictor:
    """Loads a versioned M5 model artifact and generates validated PM2.5 predictions."""

    def __init__(self, artifact: LoadedModelArtifact) -> None:
        self.artifact = artifact
        self.metadata = artifact.metadata
        self.estimator = artifact.estimator
        self.feature_columns: list[str] = list(self.metadata["feature_columns"])
        self.categorical_features: list[str] = list(
            self.metadata.get("categorical_features", [])
        )
        self.numeric_features: list[str] = list(
            self.metadata.get(
                "numeric_features",
                [col for col in self.feature_columns if col not in self.categorical_features],
            )
        )
        self.horizon_hours: int = int(self.metadata["horizon_hours"])
        self.source_type: str = str(self.metadata["source_type"])
        units = list(self.metadata.get("aq_units_trained") or ["ug/m3"])
        self.unit: str = str(units[0]) if units else "ug/m3"

    @classmethod
    def from_store(
        cls,
        *,
        source_type: str,
        model_name: str,
        version: str = "latest",
        models_dir: str | Path | None = None,
        settings: Settings | None = None,
    ) -> "PM25Predictor":
        """Load the latest or specified artifact version for `(source_type, model_name)`."""
        resolved_dir = Path(
            models_dir or (settings or get_settings()).model_artifacts_dir
        )
        store = ModelArtifactStore(resolved_dir)
        artifact = store.load_artifact(
            source_type=source_type,
            model_name=model_name,
            version=version,
        )
        return cls(artifact)

    @classmethod
    def from_dir(cls, artifact_dir: str | Path) -> "PM25Predictor":
        """Load an artifact directly from its saved version directory."""
        artifact = ModelArtifactStore().load_artifact_from_dir(artifact_dir)
        return cls(artifact)

    def _validate_and_align_row(
        self,
        row: dict[str, Any],
    ) -> tuple[str, datetime, dict[str, Any], list[str], list[str]]:
        zone_raw = row.get("zone_id")
        if zone_raw is None or not str(zone_raw).strip() or (
            isinstance(zone_raw, float) and math.isnan(zone_raw)
        ):
            raise InvalidFeatureInputError("Missing required 'zone_id' for prediction.")
        zone_id = str(zone_raw).strip()

        origin_dt = _parse_utc_datetime(row.get("timestamp_utc"))

        row_source_type = row.get("aq_source_type")
        if row_source_type is not None and not (
            isinstance(row_source_type, float) and math.isnan(row_source_type)
        ):
            cleaned_st = str(row_source_type).strip()
            if cleaned_st not in VALID_SOURCE_TYPES:
                raise SourceTypeMismatchError(f"Unknown input aq_source_type: {cleaned_st!r}.")
            if cleaned_st != self.source_type:
                raise SourceTypeMismatchError(
                    f"Input row aq_source_type={cleaned_st!r} does not match loaded model "
                    f"source_type={self.source_type!r}."
                )

        row_unit = row.get("aq_unit")
        if row_unit is not None and not (
            isinstance(row_unit, float) and math.isnan(row_unit)
        ):
            cleaned_unit = str(row_unit).strip()
            if cleaned_unit and cleaned_unit != self.unit:
                raise InvalidFeatureInputError(
                    f"Input unit {cleaned_unit!r} conflicts with model unit {self.unit!r}."
                )

        if "pm2_5_current" not in row:
            raise InvalidFeatureInputError("Missing required feature 'pm2_5_current'.")
        current_val = pd.to_numeric(row.get("pm2_5_current"), errors="coerce")
        if pd.isna(current_val) or not np.isfinite(float(current_val)) or float(current_val) < 0.0:
            raise InvalidFeatureInputError(
                f"Feature 'pm2_5_current' must be a non-negative finite number; got {row.get('pm2_5_current')!r}."
            )

        aligned: dict[str, Any] = {}
        missing_optional: list[str] = []
        warnings: list[str] = []

        if "zone_id" in self.feature_columns:
            aligned["zone_id"] = zone_id
            known_zones = set(self.metadata.get("zones_trained") or [])
            if known_zones and zone_id not in known_zones:
                warnings.append(
                    f"Zone {zone_id!r} was not observed during training; category encoding falls back to unknown."
                )

        for col in self.numeric_features:
            if col not in row or _is_missing_scalar(row[col]):
                aligned[col] = np.nan
                missing_optional.append(col)
            else:
                coerced = pd.to_numeric(row[col], errors="coerce")
                if pd.isna(coerced) or not np.isfinite(float(coerced)):
                    raise InvalidFeatureInputError(
                        f"Feature {col!r} has non-numeric or non-finite value {row[col]!r}."
                    )
                aligned[col] = float(coerced)

        if missing_optional:
            warnings.append(
                f"Missing optional numeric features imputed using training medians: {missing_optional}"
            )
        if not bool(self.metadata.get("is_dataset_sufficient", True)):
            warnings.append(
                "Loaded model was trained on a dataset flagged as insufficient for reliable real-world accuracy."
            )

        return zone_id, origin_dt, aligned, missing_optional, warnings

    def predict_one(self, features: dict[str, Any]) -> PredictionResult:
        """Validate a single feature dictionary and predict PM2.5 horizon_hours ahead."""
        results = self.predict_batch([features])
        return results[0]

    def predict_batch(
        self,
        rows: pd.DataFrame | Sequence[dict[str, Any]],
    ) -> list[PredictionResult]:
        """Validate and generate PM2.5 predictions for one or more feature rows."""
        if isinstance(rows, pd.DataFrame):
            if rows.empty:
                raise InvalidFeatureInputError("Input DataFrame for prediction is empty.")
            records = rows.to_dict(orient="records")
        else:
            records = list(rows)
            if not records:
                raise InvalidFeatureInputError("Input feature sequence for prediction is empty.")

        validated_meta: list[tuple[str, datetime, list[str], list[str]]] = []
        aligned_rows: list[dict[str, Any]] = []
        for row in records:
            zone_id, origin_dt, aligned, missing_opt, warnings = self._validate_and_align_row(row)
            validated_meta.append((zone_id, origin_dt, missing_opt, warnings))
            aligned_rows.append(aligned)

        X_pred = pd.DataFrame(aligned_rows, columns=self.feature_columns)
        raw_preds = np.asarray(self.estimator.predict(X_pred), dtype=np.float64)

        results: list[PredictionResult] = []
        for idx, pred_val in enumerate(raw_preds):
            zone_id, origin_dt, missing_opt, warnings = validated_meta[idx]
            if not np.isfinite(float(pred_val)):
                raise PredictionError(f"Model produced non-finite prediction: {pred_val!r}.")
            target_dt = origin_dt + timedelta(hours=self.horizon_hours)
            results.append(
                PredictionResult(
                    zone_id=zone_id,
                    origin_timestamp_utc=origin_dt.isoformat(),
                    prediction_timestamp_utc=target_dt.isoformat(),
                    horizon_hours=self.horizon_hours,
                    source_type=self.source_type,
                    predicted_pm2_5=round(float(pred_val), 4),
                    unit=self.unit,
                    model_name=self.artifact.model_name,
                    model_version=self.artifact.model_version,
                    artifact_dir=str(self.artifact.artifact_dir),
                    metadata={
                        "is_dataset_sufficient": bool(
                            self.metadata.get("is_dataset_sufficient", True)
                        ),
                        "training_timestamp_utc": self.metadata.get("training_timestamp_utc"),
                        "data_time_range": self.metadata.get("data_time_range"),
                        "evaluation_metrics": self.metadata.get("evaluation_metrics"),
                        "missing_optional_features": missing_opt,
                        "warnings": warnings,
                    },
                )
            )
        return results
