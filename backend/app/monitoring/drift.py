"""Statistical feature distribution drift detection for AirPulse Milestone 7."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from backend.app.models.data import SourceTypeError, validate_source_type

_NON_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {
        "zone_id",
        "zone_name",
        "timestamp_utc",
        "aq_source",
        "aq_source_type",
        "aq_unit",
        "weather_source",
        "weather_source_type",
        "hour",
        "day",
        "month",
        "weekday",
        "is_weekend",
    }
)


@dataclass
class FeatureDriftMetrics:
    """Feature-level distribution comparison between reference and current slices."""

    feature: str
    status: str  # no_drift | moderate_drift | significant_drift | insufficient_data | not_applicable
    reference_count: int
    current_count: int
    psi: float | None
    reference_mean: float | None
    current_mean: float | None
    reference_std: float | None
    current_std: float | None
    abs_mean_shift: float | None
    relative_mean_shift_pct: float | None
    drift_detected: bool | None
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature": self.feature,
            "status": self.status,
            "reference_count": self.reference_count,
            "current_count": self.current_count,
            "psi": self.psi,
            "reference_mean": self.reference_mean,
            "current_mean": self.current_mean,
            "reference_std": self.reference_std,
            "current_std": self.current_std,
            "abs_mean_shift": self.abs_mean_shift,
            "relative_mean_shift_pct": self.relative_mean_shift_pct,
            "drift_detected": self.drift_detected,
            "note": self.note,
        }


@dataclass
class DriftReport:
    """Complete statistical drift evaluation for one source type."""

    source_type: str
    status: str  # no_drift | moderate_drift | significant_drift | insufficient_data
    drift_detected: bool | None
    reference_rows: int
    current_rows: int
    reference_range_utc: tuple[str | None, str | None]
    current_range_utc: tuple[str | None, str | None]
    psi_warning_threshold: float
    psi_critical_threshold: float
    min_reference_samples: int
    min_current_samples: int
    drifted_features: list[str]
    warning_features: list[str]
    feature_reports: dict[str, FeatureDriftMetrics] = field(default_factory=dict)
    zone_drift: dict[str, dict[str, Any]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    interpretation_note: str = (
        "Feature distribution drift measures input covariate shift only and does not prove "
        "model prediction degradation without valid ground-truth evaluation."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_type": self.source_type,
            "status": self.status,
            "drift_detected": self.drift_detected,
            "reference_rows": self.reference_rows,
            "current_rows": self.current_rows,
            "reference_range_utc": list(self.reference_range_utc),
            "current_range_utc": list(self.current_range_utc),
            "psi_warning_threshold": self.psi_warning_threshold,
            "psi_critical_threshold": self.psi_critical_threshold,
            "min_reference_samples": self.min_reference_samples,
            "min_current_samples": self.min_current_samples,
            "drifted_features": self.drifted_features,
            "warning_features": self.warning_features,
            "feature_reports": {k: v.to_dict() for k, v in self.feature_reports.items()},
            "zone_drift": self.zone_drift,
            "warnings": self.warnings,
            "interpretation_note": self.interpretation_note,
        }


def compute_psi(
    reference_values: np.ndarray,
    current_values: np.ndarray,
    *,
    num_bins: int = 10,
    eps: float = 1e-6,
) -> float | None:
    """Compute Population Stability Index using reference quantile bin edges."""
    ref = np.asarray(reference_values, dtype="float64")
    curr = np.asarray(current_values, dtype="float64")
    ref = ref[np.isfinite(ref)]
    curr = curr[np.isfinite(curr)]
    if len(ref) == 0 or len(curr) == 0 or float(np.var(ref)) <= 1e-12:
        return None

    quantiles = np.linspace(0.0, 1.0, num_bins + 1)
    edges = np.quantile(ref, quantiles)
    edges = np.unique(edges)
    if len(edges) < 3:
        min_v = float(min(np.min(ref), np.min(curr)))
        max_v = float(max(np.max(ref), np.max(curr)))
        if max_v <= min_v:
            return None
        edges = np.linspace(min_v, max_v, min(num_bins, 5) + 1)

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    curr_counts, _ = np.histogram(curr, bins=edges)

    ref_props = np.clip(ref_counts / float(len(ref)), eps, None)
    curr_props = np.clip(curr_counts / float(len(curr)), eps, None)
    ref_props = ref_props / ref_props.sum()
    curr_props = curr_props / curr_props.sum()

    psi_val = float(np.sum((curr_props - ref_props) * np.log(curr_props / ref_props)))
    return round(max(0.0, psi_val), 6)


def split_reference_and_current(
    df: pd.DataFrame,
    *,
    source_type: str,
    reference_fraction: float = 0.65,
    reference_end_utc: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronologically partition single-source rows into baseline reference and current windows."""
    resolved = validate_source_type(source_type)
    if df.empty or "timestamp_utc" not in df.columns:
        return pd.DataFrame(columns=df.columns), pd.DataFrame(columns=df.columns)

    scoped = (
        df[df["aq_source_type"].astype(str).str.strip() == resolved].copy()
        if "aq_source_type" in df.columns
        else df.copy()
    )
    if scoped.empty:
        return scoped, scoped.copy()

    scoped["_parsed_ts"] = pd.to_datetime(scoped["timestamp_utc"], utc=True, errors="coerce")
    scoped = scoped.dropna(subset=["_parsed_ts"]).sort_values("_parsed_ts", kind="mergesort")
    if scoped.empty:
        return pd.DataFrame(columns=df.columns), pd.DataFrame(columns=df.columns)

    if reference_end_utc is not None:
        cutoff = pd.to_datetime(reference_end_utc, utc=True)
        ref_df = scoped[scoped["_parsed_ts"] <= cutoff].drop(columns=["_parsed_ts"]).reset_index(drop=True)
        curr_df = scoped[scoped["_parsed_ts"] > cutoff].drop(columns=["_parsed_ts"]).reset_index(drop=True)
        return ref_df, curr_df

    unique_ts = sorted(scoped["_parsed_ts"].unique().tolist())
    if len(unique_ts) < 2:
        return pd.DataFrame(columns=df.columns), scoped.drop(columns=["_parsed_ts"]).reset_index(drop=True)

    cutoff_idx = max(0, min(len(unique_ts) - 2, int(round(len(unique_ts) * reference_fraction)) - 1))
    cutoff = unique_ts[cutoff_idx]
    ref_df = scoped[scoped["_parsed_ts"] <= cutoff].drop(columns=["_parsed_ts"]).reset_index(drop=True)
    curr_df = scoped[scoped["_parsed_ts"] > cutoff].drop(columns=["_parsed_ts"]).reset_index(drop=True)
    return ref_df, curr_df


def _validate_single_source_frame(df: pd.DataFrame, source_type: str, label: str) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    if "aq_source_type" not in df.columns:
        return df.copy()
    present = {
        str(val).strip()
        for val in df["aq_source_type"].dropna().unique().tolist()
        if str(val).strip()
    }
    if len(present) > 1 or (present and present != {source_type}):
        raise SourceTypeError(
            f"{label} contains mixed or mismatched source types {sorted(present)} "
            f"(expected {source_type!r})."
        )
    return df.copy()


def _ts_range_and_hours(df: pd.DataFrame) -> tuple[str | None, str | None, int]:
    if df.empty or "timestamp_utc" not in df.columns:
        return None, None, 0
    ts = pd.to_datetime(df["timestamp_utc"], utc=True, errors="coerce").dropna()
    if ts.empty:
        return None, None, 0
    return (
        ts.min().to_pydatetime().isoformat(),
        ts.max().to_pydatetime().isoformat(),
        int(ts.nunique()),
    )


def evaluate_feature_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    *,
    source_type: str,
    features: Sequence[str] | None = None,
    psi_warning_threshold: float = 0.1,
    psi_critical_threshold: float = 0.25,
    min_reference_samples: int = 30,
    min_current_samples: int = 20,
    min_zone_samples: int = 20,
    min_reference_hours: int = 0,
    min_current_hours: int = 0,
) -> DriftReport:
    """Detect covariate feature drift using PSI without fabricating signals on sparse data."""
    resolved_source_type = validate_source_type(source_type)
    ref = _validate_single_source_frame(reference_df, resolved_source_type, "reference_df")
    curr = _validate_single_source_frame(current_df, resolved_source_type, "current_df")

    ref_min, ref_max, ref_hours = _ts_range_and_hours(ref)
    curr_min, curr_max, curr_hours = _ts_range_and_hours(curr)
    ref_range = (ref_min, ref_max)
    curr_range = (curr_min, curr_max)
    warnings: list[str] = []

    insufficient_samples = len(ref) < min_reference_samples or len(curr) < min_current_samples
    insufficient_hours = (
        (min_reference_hours > 0 and ref_hours < min_reference_hours)
        or (min_current_hours > 0 and curr_hours < min_current_hours)
    )
    if insufficient_samples or insufficient_hours:
        warnings.append(
            f"Insufficient baseline/current coverage for drift detection ({resolved_source_type}): "
            f"reference={len(ref)} rows / {ref_hours}h (min {min_reference_samples} rows, {min_reference_hours}h), "
            f"current={len(curr)} rows / {curr_hours}h (min {min_current_samples} rows, {min_current_hours}h)."
        )
        return DriftReport(
            source_type=resolved_source_type,
            status="insufficient_data",
            drift_detected=None,
            reference_rows=int(len(ref)),
            current_rows=int(len(curr)),
            reference_range_utc=ref_range,
            current_range_utc=curr_range,
            psi_warning_threshold=psi_warning_threshold,
            psi_critical_threshold=psi_critical_threshold,
            min_reference_samples=min_reference_samples,
            min_current_samples=min_current_samples,
            drifted_features=[],
            warning_features=[],
            feature_reports={},
            zone_drift={},
            warnings=warnings,
        )

    candidate_features = (
        list(features)
        if features is not None
        else [
            col
            for col in ref.columns
            if col not in _NON_FEATURE_COLUMNS and not col.startswith("target_") and col in curr.columns
        ]
    )

    feature_reports: dict[str, FeatureDriftMetrics] = {}
    drifted_features: list[str] = []
    warning_features: list[str] = []

    for col in candidate_features:
        if col not in ref.columns or col not in curr.columns:
            continue
        ref_vals = pd.to_numeric(ref[col], errors="coerce").dropna().to_numpy(dtype="float64")
        curr_vals = pd.to_numeric(curr[col], errors="coerce").dropna().to_numpy(dtype="float64")
        ref_vals = ref_vals[np.isfinite(ref_vals)]
        curr_vals = curr_vals[np.isfinite(curr_vals)]

        if len(ref_vals) < min_reference_samples or len(curr_vals) < min_current_samples:
            feature_reports[col] = FeatureDriftMetrics(
                feature=col,
                status="insufficient_data",
                reference_count=int(len(ref_vals)),
                current_count=int(len(curr_vals)),
                psi=None,
                reference_mean=round(float(np.mean(ref_vals)), 4) if len(ref_vals) else None,
                current_mean=round(float(np.mean(curr_vals)), 4) if len(curr_vals) else None,
                reference_std=round(float(np.std(ref_vals)), 4) if len(ref_vals) else None,
                current_std=round(float(np.std(curr_vals)), 4) if len(curr_vals) else None,
                abs_mean_shift=None,
                relative_mean_shift_pct=None,
                drift_detected=None,
                note=(
                    f"Non-null samples below thresholds (ref={len(ref_vals)}/{min_reference_samples}, "
                    f"curr={len(curr_vals)}/{min_current_samples})."
                ),
            )
            continue

        ref_mean = float(np.mean(ref_vals))
        curr_mean = float(np.mean(curr_vals))
        ref_std = float(np.std(ref_vals))
        curr_std = float(np.std(curr_vals))
        abs_shift = abs(curr_mean - ref_mean)
        rel_shift = (abs_shift / abs(ref_mean) * 100.0) if abs(ref_mean) > 1e-9 else None

        psi_val = compute_psi(ref_vals, curr_vals)
        if psi_val is None:
            feature_reports[col] = FeatureDriftMetrics(
                feature=col,
                status="not_applicable",
                reference_count=int(len(ref_vals)),
                current_count=int(len(curr_vals)),
                psi=None,
                reference_mean=round(ref_mean, 4),
                current_mean=round(curr_mean, 4),
                reference_std=round(ref_std, 4),
                current_std=round(curr_std, 4),
                abs_mean_shift=round(abs_shift, 4),
                relative_mean_shift_pct=round(rel_shift, 2) if rel_shift is not None else None,
                drift_detected=None,
                note="Constant or near-zero variance in reference distribution.",
            )
            continue

        if psi_val >= psi_critical_threshold:
            f_status = "significant_drift"
            drift_flag = True
            drifted_features.append(col)
        elif psi_val >= psi_warning_threshold:
            f_status = "moderate_drift"
            drift_flag = False
            warning_features.append(col)
        else:
            f_status = "no_drift"
            drift_flag = False

        feature_reports[col] = FeatureDriftMetrics(
            feature=col,
            status=f_status,
            reference_count=int(len(ref_vals)),
            current_count=int(len(curr_vals)),
            psi=psi_val,
            reference_mean=round(ref_mean, 4),
            current_mean=round(curr_mean, 4),
            reference_std=round(ref_std, 4),
            current_std=round(curr_std, 4),
            abs_mean_shift=round(abs_shift, 4),
            relative_mean_shift_pct=round(rel_shift, 2) if rel_shift is not None else None,
            drift_detected=drift_flag,
        )

    # Zone-level PM2.5 drift where sufficient samples exist
    zone_drift: dict[str, dict[str, Any]] = {}
    if "zone_id" in ref.columns and "zone_id" in curr.columns and "pm2_5_current" in ref.columns:
        zones = sorted(
            set(ref["zone_id"].dropna().astype(str)) | set(curr["zone_id"].dropna().astype(str))
        )
        for zid in zones:
            z_ref = pd.to_numeric(
                ref.loc[ref["zone_id"].astype(str) == zid, "pm2_5_current"],
                errors="coerce",
            ).dropna().to_numpy(dtype="float64")
            z_curr = pd.to_numeric(
                curr.loc[curr["zone_id"].astype(str) == zid, "pm2_5_current"],
                errors="coerce",
            ).dropna().to_numpy(dtype="float64")
            if len(z_ref) < min_zone_samples or len(z_curr) < min_zone_samples:
                zone_drift[zid] = {
                    "status": "insufficient_data",
                    "reference_count": int(len(z_ref)),
                    "current_count": int(len(z_curr)),
                    "pm2_5_psi": None,
                    "drift_detected": None,
                }
                continue
            z_psi = compute_psi(z_ref, z_curr)
            if z_psi is None:
                z_status = "not_applicable"
                z_flag = None
            elif z_psi >= psi_critical_threshold:
                z_status = "significant_drift"
                z_flag = True
            elif z_psi >= psi_warning_threshold:
                z_status = "moderate_drift"
                z_flag = False
            else:
                z_status = "no_drift"
                z_flag = False
            zone_drift[zid] = {
                "status": z_status,
                "reference_count": int(len(z_ref)),
                "current_count": int(len(z_curr)),
                "pm2_5_psi": z_psi,
                "reference_mean": round(float(np.mean(z_ref)), 4),
                "current_mean": round(float(np.mean(z_curr)), 4),
                "drift_detected": z_flag,
            }

    evaluated_statuses = {
        m.status for m in feature_reports.values() if m.status not in ("insufficient_data", "not_applicable")
    }
    if not evaluated_statuses:
        overall_status = "insufficient_data"
        drift_detected: bool | None = None
        warnings.append("No features met minimum sample or variance requirements for PSI drift checks.")
    elif drifted_features:
        overall_status = "significant_drift"
        drift_detected = True
        warnings.append(
            f"Significant covariate drift (PSI >= {psi_critical_threshold}) detected for: {drifted_features}."
        )
    elif warning_features:
        overall_status = "moderate_drift"
        drift_detected = False
        warnings.append(
            f"Moderate covariate shift (PSI >= {psi_warning_threshold}) observed for: {warning_features}."
        )
    else:
        overall_status = "no_drift"
        drift_detected = False

    return DriftReport(
        source_type=resolved_source_type,
        status=overall_status,
        drift_detected=drift_detected,
        reference_rows=int(len(ref)),
        current_rows=int(len(curr)),
        reference_range_utc=ref_range,
        current_range_utc=curr_range,
        psi_warning_threshold=psi_warning_threshold,
        psi_critical_threshold=psi_critical_threshold,
        min_reference_samples=min_reference_samples,
        min_current_samples=min_current_samples,
        drifted_features=drifted_features,
        warning_features=warning_features,
        feature_reports=feature_reports,
        zone_drift=zone_drift,
        warnings=warnings,
    )
