"""Prediction distribution and validity monitoring for AirPulse Milestone 7."""

from collections.abc import Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.app.models.data import SourceTypeError, validate_source_type
from backend.app.models.predictor import PredictionResult
from backend.app.monitoring.drift import compute_psi


@dataclass
class PredictionHealthResult:
    """Structured monitoring summary for generated PM2.5 predictions."""

    source_type: str
    status: str  # healthy | warning | critical | no_predictions
    prediction_count: int
    valid_count: int
    invalid_count: int
    negative_count: int
    mean: float | None
    median: float | None
    min_value: float | None
    max_value: float | None
    std: float | None
    models_present: list[str]
    versions_present: list[str]
    earliest_prediction_utc: str | None
    latest_prediction_utc: str | None
    by_zone: dict[str, dict[str, Any]] = field(default_factory=dict)
    by_model: dict[str, dict[str, Any]] = field(default_factory=dict)
    distribution_shift: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_type": self.source_type,
            "status": self.status,
            "prediction_count": self.prediction_count,
            "valid_count": self.valid_count,
            "invalid_count": self.invalid_count,
            "negative_count": self.negative_count,
            "mean": self.mean,
            "median": self.median,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "std": self.std,
            "models_present": self.models_present,
            "versions_present": self.versions_present,
            "earliest_prediction_utc": self.earliest_prediction_utc,
            "latest_prediction_utc": self.latest_prediction_utc,
            "by_zone": self.by_zone,
            "by_model": self.by_model,
            "distribution_shift": self.distribution_shift,
            "warnings": self.warnings,
            "errors": self.errors,
        }


def prediction_log_path(monitoring_dir: str | Path, source_type: str) -> Path:
    """Return path to per-source JSONL prediction audit log."""
    validated = validate_source_type(source_type)
    return Path(monitoring_dir) / f"predictions_{validated}.jsonl"


def record_prediction_events(
    predictions: Sequence[PredictionResult | dict[str, Any]],
    *,
    monitoring_dir: str | Path,
    source_type: str,
) -> Path:
    """Append real prediction events to the source-specific monitoring log."""
    validated = validate_source_type(source_type)
    target = prediction_log_path(monitoring_dir, validated)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for item in predictions:
        payload = item.to_dict() if isinstance(item, PredictionResult) else dict(item)
        item_st = str(payload.get("source_type") or "").strip()
        if item_st != validated:
            raise SourceTypeError(
                f"Cannot record prediction with source_type={item_st!r} into {validated!r} log."
            )
        lines.append(json.dumps(payload, default=str))

    with target.open("a", encoding="utf-8") as handle:
        for line in lines:
            handle.write(line + "\n")
    return target


def load_prediction_history(
    monitoring_dir: str | Path,
    *,
    source_type: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Load persisted prediction events for one source type, reporting corrupt lines cleanly."""
    validated = validate_source_type(source_type)
    path = prediction_log_path(monitoring_dir, validated)
    if not path.exists():
        return pd.DataFrame(), []

    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    corrupt_lines = 0
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                rows.append(obj)
            else:
                corrupt_lines += 1
        except json.JSONDecodeError:
            corrupt_lines += 1

    if corrupt_lines > 0:
        warnings.append(
            f"Skipped {corrupt_lines} corrupt JSONL lines while reading {path.name}."
        )
    if not rows:
        return pd.DataFrame(), warnings
    return pd.DataFrame(rows), warnings


def _coerce_prediction_frame(
    predictions: pd.DataFrame | Sequence[PredictionResult | dict[str, Any]] | None,
) -> pd.DataFrame:
    if predictions is None:
        return pd.DataFrame()
    if isinstance(predictions, pd.DataFrame):
        return predictions.copy()
    records = [
        item.to_dict() if isinstance(item, PredictionResult) else dict(item)
        for item in predictions
    ]
    return pd.DataFrame(records) if records else pd.DataFrame()


def evaluate_prediction_health(
    predictions: pd.DataFrame | Sequence[PredictionResult | dict[str, Any]] | None,
    *,
    source_type: str,
    reference_predictions: pd.DataFrame | Sequence[PredictionResult | dict[str, Any]] | None = None,
    psi_warning_threshold: float = 0.1,
    psi_critical_threshold: float = 0.25,
    min_shift_samples: int = 20,
    max_plausible_pm25: float = 1000.0,
) -> PredictionHealthResult:
    """Monitor prediction validity, summary statistics, and optional distribution shift."""
    resolved_source_type = validate_source_type(source_type)
    df = _coerce_prediction_frame(predictions)
    warnings: list[str] = []
    errors: list[str] = []

    if df.empty:
        return PredictionHealthResult(
            source_type=resolved_source_type,
            status="no_predictions",
            prediction_count=0,
            valid_count=0,
            invalid_count=0,
            negative_count=0,
            mean=None,
            median=None,
            min_value=None,
            max_value=None,
            std=None,
            models_present=[],
            versions_present=[],
            earliest_prediction_utc=None,
            latest_prediction_utc=None,
            distribution_shift={
                "status": "insufficient_data",
                "psi": None,
                "note": "No prediction records available for monitoring.",
            },
            warnings=[
                f"No logged or supplied predictions available for source_type={resolved_source_type!r}."
            ],
        )

    if "source_type" in df.columns:
        present_st = {
            str(val).strip()
            for val in df["source_type"].dropna().unique().tolist()
            if str(val).strip()
        }
        if len(present_st) > 1 or (present_st and present_st != {resolved_source_type}):
            raise SourceTypeError(
                f"Prediction records contain mixed or mismatched source_type={sorted(present_st)!r} "
                f"(expected {resolved_source_type!r})."
            )

    total_count = int(len(df))
    raw_vals = df["predicted_pm2_5"] if "predicted_pm2_5" in df.columns else pd.Series([np.nan] * total_count)
    num_vals = pd.to_numeric(raw_vals, errors="coerce")
    finite_mask = np.isfinite(num_vals.to_numpy(dtype="float64"))
    valid_vals = num_vals.loc[finite_mask]
    invalid_count = int(total_count - int(finite_mask.sum()))
    negative_count = int((valid_vals < 0.0).sum())
    extreme_count = int((valid_vals > max_plausible_pm25).sum())

    if invalid_count > 0:
        errors.append(f"Detected {invalid_count} missing or non-finite predictions.")
    if negative_count > 0:
        errors.append(f"Detected {negative_count} negative PM2.5 predictions.")
    if extreme_count > 0:
        warnings.append(
            f"Detected {extreme_count} extreme predictions exceeding {max_plausible_pm25} ug/m3."
        )

    positive_valid = valid_vals[valid_vals >= 0.0]
    valid_count = int(len(valid_vals))
    mean_val = round(float(valid_vals.mean()), 4) if valid_count else None
    median_val = round(float(valid_vals.median()), 4) if valid_count else None
    min_val = round(float(valid_vals.min()), 4) if valid_count else None
    max_val = round(float(valid_vals.max()), 4) if valid_count else None
    std_val = round(float(valid_vals.std(ddof=0)), 4) if valid_count else None

    models_present = (
        sorted({str(v).strip() for v in df["model_name"].dropna().tolist() if str(v).strip()})
        if "model_name" in df.columns
        else []
    )
    versions_present = (
        sorted({str(v).strip() for v in df["model_version"].dropna().tolist() if str(v).strip()})
        if "model_version" in df.columns
        else []
    )

    ts_col = "prediction_timestamp_utc" if "prediction_timestamp_utc" in df.columns else "origin_timestamp_utc"
    earliest_iso: str | None = None
    latest_iso: str | None = None
    if ts_col in df.columns:
        parsed_ts = pd.to_datetime(df[ts_col], utc=True, errors="coerce").dropna()
        if not parsed_ts.empty:
            earliest_iso = parsed_ts.min().to_pydatetime().isoformat()
            latest_iso = parsed_ts.max().to_pydatetime().isoformat()

    by_zone: dict[str, dict[str, Any]] = {}
    if "zone_id" in df.columns:
        df_work = df.copy()
        df_work["_val"] = num_vals
        for zid, grp in df_work.groupby(df_work["zone_id"].astype(str).str.strip(), sort=True):
            g_vals = grp["_val"][np.isfinite(grp["_val"].to_numpy(dtype="float64"))]
            by_zone[str(zid)] = {
                "prediction_count": int(len(grp)),
                "valid_count": int(len(g_vals)),
                "invalid_count": int(len(grp) - len(g_vals)),
                "negative_count": int((g_vals < 0.0).sum()),
                "mean": round(float(g_vals.mean()), 4) if not g_vals.empty else None,
                "median": round(float(g_vals.median()), 4) if not g_vals.empty else None,
                "min_value": round(float(g_vals.min()), 4) if not g_vals.empty else None,
                "max_value": round(float(g_vals.max()), 4) if not g_vals.empty else None,
            }

    by_model: dict[str, dict[str, Any]] = {}
    if "model_name" in df.columns:
        df_work = df.copy()
        df_work["_val"] = num_vals
        for mname, grp in df_work.groupby(df_work["model_name"].astype(str).str.strip(), sort=True):
            g_vals = grp["_val"][np.isfinite(grp["_val"].to_numpy(dtype="float64"))]
            m_versions = (
                sorted({str(v) for v in grp["model_version"].dropna().tolist()})
                if "model_version" in grp.columns
                else []
            )
            by_model[str(mname)] = {
                "prediction_count": int(len(grp)),
                "versions": m_versions,
                "mean": round(float(g_vals.mean()), 4) if not g_vals.empty else None,
                "min_value": round(float(g_vals.min()), 4) if not g_vals.empty else None,
                "max_value": round(float(g_vals.max()), 4) if not g_vals.empty else None,
            }

    # Prediction distribution shift comparison if reference predictions are supplied
    distribution_shift: dict[str, Any] = {
        "status": "insufficient_data",
        "psi": None,
        "note": "No baseline prediction reference provided or sample size insufficient.",
    }
    ref_df = _coerce_prediction_frame(reference_predictions)
    if not ref_df.empty and "predicted_pm2_5" in ref_df.columns:
        if "source_type" in ref_df.columns:
            ref_st = {
                str(v).strip()
                for v in ref_df["source_type"].dropna().unique().tolist()
                if str(v).strip()
            }
            if ref_st and ref_st != {resolved_source_type}:
                raise SourceTypeError(
                    f"Reference predictions have conflicting source_type={sorted(ref_st)!r}."
                )
        ref_nums = pd.to_numeric(ref_df["predicted_pm2_5"], errors="coerce").dropna().to_numpy(dtype="float64")
        ref_nums = ref_nums[np.isfinite(ref_nums)]
        curr_nums = positive_valid.to_numpy(dtype="float64")
        if len(ref_nums) >= min_shift_samples and len(curr_nums) >= min_shift_samples:
            pred_psi = compute_psi(ref_nums, curr_nums)
            if pred_psi is None:
                shift_status = "not_applicable"
            elif pred_psi >= psi_critical_threshold:
                shift_status = "significant_shift"
                warnings.append(
                    f"Prediction output distribution shifted substantially (PSI={pred_psi:.4f})."
                )
            elif pred_psi >= psi_warning_threshold:
                shift_status = "moderate_shift"
                warnings.append(
                    f"Moderate prediction distribution shift observed (PSI={pred_psi:.4f})."
                )
            else:
                shift_status = "no_shift"
            distribution_shift = {
                "status": shift_status,
                "psi": pred_psi,
                "reference_count": int(len(ref_nums)),
                "current_count": int(len(curr_nums)),
                "reference_mean": round(float(np.mean(ref_nums)), 4),
                "current_mean": round(float(np.mean(curr_nums)), 4),
            }

    if errors:
        status = "critical"
    elif warnings:
        status = "warning"
    else:
        status = "healthy"

    return PredictionHealthResult(
        source_type=resolved_source_type,
        status=status,
        prediction_count=total_count,
        valid_count=valid_count,
        invalid_count=invalid_count,
        negative_count=negative_count,
        mean=mean_val,
        median=median_val,
        min_value=min_val,
        max_value=max_val,
        std=std_val,
        models_present=models_present,
        versions_present=versions_present,
        earliest_prediction_utc=earliest_iso,
        latest_prediction_utc=latest_iso,
        by_zone=by_zone,
        by_model=by_model,
        distribution_shift=distribution_shift,
        warnings=warnings,
        errors=errors,
    )
