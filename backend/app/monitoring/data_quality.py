"""Input data quality checks for AirPulse Milestone 7 monitoring."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from backend.app.config.zones import ZONES_BY_ID
from backend.app.models.data import SourceTypeError, validate_source_type

EXPECTED_FEATURE_RANGES: dict[str, tuple[float, float]] = {
    "pm2_5_current": (0.0, 1000.0),
    "pm2_5_lag_1h": (0.0, 1000.0),
    "pm2_5_lag_2h": (0.0, 1000.0),
    "pm2_5_lag_3h": (0.0, 1000.0),
    "pm2_5_lag_6h": (0.0, 1000.0),
    "pm2_5_lag_12h": (0.0, 1000.0),
    "pm2_5_rolling_mean_3h": (0.0, 1000.0),
    "pm2_5_rolling_mean_6h": (0.0, 1000.0),
    "pm2_5_rolling_mean_12h": (0.0, 1000.0),
    "temperature_2m": (-20.0, 60.0),
    "relative_humidity_2m": (0.0, 100.0),
    "wind_speed_10m": (0.0, 200.0),
    "wind_direction_10m": (0.0, 360.0),
    "surface_pressure": (500.0, 1100.0),
    "precipitation": (0.0, 500.0),
    "hour": (0.0, 23.0),
    "month": (1.0, 12.0),
    "weekday": (0.0, 6.0),
}

_REQUIRED_COLUMNS: tuple[str, ...] = (
    "zone_id",
    "timestamp_utc",
    "aq_source",
    "aq_source_type",
    "pm2_5_current",
)


@dataclass
class DataQualityResult:
    """Structured data quality audit for one isolated source type."""

    source_type: str
    status: str  # healthy | warning | critical | insufficient_data
    evaluated_at_utc: str
    total_rows: int
    distinct_timestamps: int
    aq_sources_present: list[str]
    aq_units_present: list[str]
    earliest_timestamp_utc: str | None
    latest_timestamp_utc: str | None
    freshness_age_hours: float | None
    is_stale: bool
    missing_required_columns: list[str]
    duplicate_row_count: int
    invalid_timestamp_count: int
    negative_pm25_count: int
    non_finite_pm25_count: int
    missing_pm25_count: int
    missing_target_count: int | None
    out_of_range_counts: dict[str, int]
    missing_value_counts: dict[str, int]
    missing_value_pct: dict[str, float]
    zone_coverage: dict[str, dict[str, Any]]
    uncovered_zones: list[str]
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize data quality summary into JSON-safe dictionary."""
        return {
            "source_type": self.source_type,
            "status": self.status,
            "evaluated_at_utc": self.evaluated_at_utc,
            "total_rows": self.total_rows,
            "distinct_timestamps": self.distinct_timestamps,
            "aq_sources_present": self.aq_sources_present,
            "aq_units_present": self.aq_units_present,
            "earliest_timestamp_utc": self.earliest_timestamp_utc,
            "latest_timestamp_utc": self.latest_timestamp_utc,
            "freshness_age_hours": self.freshness_age_hours,
            "is_stale": self.is_stale,
            "missing_required_columns": self.missing_required_columns,
            "duplicate_row_count": self.duplicate_row_count,
            "invalid_timestamp_count": self.invalid_timestamp_count,
            "negative_pm25_count": self.negative_pm25_count,
            "non_finite_pm25_count": self.non_finite_pm25_count,
            "missing_pm25_count": self.missing_pm25_count,
            "missing_target_count": self.missing_target_count,
            "out_of_range_counts": self.out_of_range_counts,
            "missing_value_counts": self.missing_value_counts,
            "missing_value_pct": self.missing_value_pct,
            "zone_coverage": self.zone_coverage,
            "uncovered_zones": self.uncovered_zones,
            "warnings": self.warnings,
            "errors": self.errors,
        }


def _scope_source_dataframe(
    df: pd.DataFrame,
    *,
    source_type: str,
    require_single_source_type: bool = False,
) -> pd.DataFrame:
    validated = validate_source_type(source_type)
    if df.empty:
        return df.copy()
    if "aq_source_type" not in df.columns:
        return df.copy()

    present = {
        str(val).strip()
        for val in df["aq_source_type"].dropna().unique().tolist()
        if str(val).strip()
    }
    if require_single_source_type and (len(present) > 1 or (present and present != {validated})):
        raise SourceTypeError(
            f"Expected dataset exclusively for source_type={validated!r}; found {sorted(present)}."
        )
    return df[df["aq_source_type"].astype(str).str.strip() == validated].copy()


def evaluate_data_quality(
    df: pd.DataFrame,
    *,
    source_type: str,
    horizon_hours: int = 3,
    expected_unit: str = "ug/m3",
    staleness_threshold_hours: float = 6.0,
    now_utc: datetime | None = None,
    require_single_source_type: bool = False,
) -> DataQualityResult:
    """Inspect input dataset integrity without silently dropping invalid rows."""
    resolved_source_type = validate_source_type(source_type)
    resolved_now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    now_iso = resolved_now.isoformat()

    scoped = _scope_source_dataframe(
        df,
        source_type=resolved_source_type,
        require_single_source_type=require_single_source_type,
    )

    missing_required = [col for col in _REQUIRED_COLUMNS if col not in scoped.columns]
    errors: list[str] = []
    warnings: list[str] = []

    if missing_required:
        errors.append(f"Missing required columns: {missing_required}")

    if scoped.empty:
        warnings.append(f"No rows available for source_type={resolved_source_type!r}.")
        zone_cov = {
            zid: {
                "zone_name": zone.name,
                "row_count": 0,
                "distinct_hours": 0,
                "earliest_utc": None,
                "latest_utc": None,
                "missing_pm25_count": 0,
                "duplicate_count": 0,
                "data_quality_status": "insufficient_data",
            }
            for zid, zone in sorted(ZONES_BY_ID.items())
        }
        return DataQualityResult(
            source_type=resolved_source_type,
            status="critical" if errors else "insufficient_data",
            evaluated_at_utc=now_iso,
            total_rows=0,
            distinct_timestamps=0,
            aq_sources_present=[],
            aq_units_present=[],
            earliest_timestamp_utc=None,
            latest_timestamp_utc=None,
            freshness_age_hours=None,
            is_stale=False,
            missing_required_columns=missing_required,
            duplicate_row_count=0,
            invalid_timestamp_count=0,
            negative_pm25_count=0,
            non_finite_pm25_count=0,
            missing_pm25_count=0,
            missing_target_count=None,
            out_of_range_counts={},
            missing_value_counts={},
            missing_value_pct={},
            zone_coverage=zone_cov,
            uncovered_zones=sorted(ZONES_BY_ID.keys()),
            warnings=warnings,
            errors=errors,
        )

    total_rows = int(len(scoped))

    # Provenance & unit checks
    aq_sources_present = (
        sorted({str(v).strip() for v in scoped["aq_source"].dropna().tolist() if str(v).strip()})
        if "aq_source" in scoped.columns
        else []
    )
    aq_units_present = (
        sorted({str(v).strip() for v in scoped["aq_unit"].dropna().tolist() if str(v).strip()})
        if "aq_unit" in scoped.columns
        else []
    )
    if len(aq_units_present) > 1:
        errors.append(
            f"Incompatible air-quality units mixed in {resolved_source_type}: {aq_units_present}."
        )
    elif aq_units_present and aq_units_present != [expected_unit]:
        errors.append(
            f"Unexpected air-quality unit {aq_units_present[0]!r}; expected {expected_unit!r}."
        )

    # Timestamp checks
    invalid_timestamp_count = 0
    distinct_timestamps = 0
    earliest_iso: str | None = None
    latest_iso: str | None = None
    freshness_age_hours: float | None = None
    is_stale = False

    if "timestamp_utc" in scoped.columns:
        parsed_ts = pd.to_datetime(scoped["timestamp_utc"], utc=True, errors="coerce")
        invalid_timestamp_count = int(parsed_ts.isna().sum())
        if invalid_timestamp_count > 0:
            errors.append(f"Detected {invalid_timestamp_count} invalid or unparseable timestamps.")
        valid_ts = parsed_ts.dropna()
        if not valid_ts.empty:
            distinct_timestamps = int(valid_ts.nunique())
            min_ts = valid_ts.min().to_pydatetime().astimezone(timezone.utc)
            max_ts = valid_ts.max().to_pydatetime().astimezone(timezone.utc)
            earliest_iso = min_ts.isoformat()
            latest_iso = max_ts.isoformat()
            age_hours = (resolved_now - max_ts).total_seconds() / 3600.0
            freshness_age_hours = round(max(0.0, age_hours), 3)
            if resolved_source_type == "ground_observation" and age_hours > staleness_threshold_hours:
                is_stale = True
                warnings.append(
                    f"Latest ground observation is {freshness_age_hours:.2f}h old "
                    f"(exceeds {staleness_threshold_hours:.1f}h threshold)."
                )
    else:
        parsed_ts = pd.Series([pd.NaT] * total_rows, index=scoped.index)

    # Duplicate checks on full original rows (preserving invalid counts accurately)
    duplicate_row_count = 0
    if "zone_id" in scoped.columns and "timestamp_utc" in scoped.columns:
        dup_work = pd.DataFrame(
            {
                "zone_id": scoped["zone_id"].astype(str).str.strip(),
                "ts": parsed_ts,
            }
        )
        if "aq_source" in scoped.columns:
            dup_work["aq_source"] = scoped["aq_source"].astype(str).str.strip()
        valid_key_mask = dup_work["ts"].notna() & scoped["zone_id"].notna()
        duplicate_row_count = int(dup_work.loc[valid_key_mask].duplicated(keep="first").sum())
        if duplicate_row_count > 0:
            warnings.append(
                f"Detected {duplicate_row_count} duplicate (zone_id, timestamp_utc) rows."
            )

    # PM2.5 validity checks
    negative_pm25_count = 0
    non_finite_pm25_count = 0
    missing_pm25_count = 0
    if "pm2_5_current" in scoped.columns:
        raw_pm25 = scoped["pm2_5_current"]
        missing_pm25_count = int(raw_pm25.isna().sum())
        num_pm25 = pd.to_numeric(raw_pm25, errors="coerce")
        coercion_failures = int((~raw_pm25.isna() & num_pm25.isna()).sum())
        inf_count = int(np.isinf(num_pm25.dropna().to_numpy(dtype="float64")).sum())
        non_finite_pm25_count = coercion_failures + inf_count
        negative_pm25_count = int((num_pm25 < 0.0).sum())
        if negative_pm25_count > 0:
            errors.append(f"Detected {negative_pm25_count} negative pm2_5_current values.")
        if non_finite_pm25_count > 0:
            errors.append(
                f"Detected {non_finite_pm25_count} non-numeric/non-finite pm2_5_current values."
            )
        if missing_pm25_count > 0:
            warnings.append(f"Detected {missing_pm25_count} missing pm2_5_current values.")
        if missing_pm25_count + non_finite_pm25_count == total_rows:
            errors.append("All rows have missing or non-finite pm2_5_current values.")

    target_col = f"target_pm2_5_{horizon_hours}h"
    missing_target_count: int | None = None
    if target_col in scoped.columns:
        missing_target_count = int(pd.to_numeric(scoped[target_col], errors="coerce").isna().sum())
        if missing_target_count > 0:
            warnings.append(
                f"{missing_target_count}/{total_rows} rows lack future {target_col} values."
            )

    # Feature missingness and physical range checks
    missing_value_counts: dict[str, int] = {}
    missing_value_pct: dict[str, float] = {}
    out_of_range_counts: dict[str, int] = {}

    for col in scoped.columns:
        null_count = int(scoped[col].isna().sum())
        if null_count > 0:
            missing_value_counts[col] = null_count
            missing_value_pct[col] = round((null_count / total_rows) * 100.0, 2)

        if col in EXPECTED_FEATURE_RANGES:
            low, high = EXPECTED_FEATURE_RANGES[col]
            numeric_series = pd.to_numeric(scoped[col], errors="coerce")
            valid_nums = numeric_series[np.isfinite(numeric_series)]
            oor_count = int(((valid_nums < low) | (valid_nums > high)).sum())
            if oor_count > 0:
                out_of_range_counts[col] = oor_count
                warnings.append(
                    f"Feature {col!r} has {oor_count} values outside [{low}, {high}]."
                )

    # Zone coverage across all 10 Bengaluru zones
    zone_coverage: dict[str, dict[str, Any]] = {}
    uncovered_zones: list[str] = []
    if "zone_id" in scoped.columns:
        work = scoped.copy()
        work["_parsed_ts"] = parsed_ts
        work["_zone_clean"] = work["zone_id"].astype(str).str.strip()
        for zid, zone in sorted(ZONES_BY_ID.items()):
            z_df = work[work["_zone_clean"] == zid]
            z_rows = int(len(z_df))
            if z_rows == 0:
                uncovered_zones.append(zid)
                zone_coverage[zid] = {
                    "zone_name": zone.name,
                    "row_count": 0,
                    "distinct_hours": 0,
                    "earliest_utc": None,
                    "latest_utc": None,
                    "missing_pm25_count": 0,
                    "duplicate_count": 0,
                    "data_quality_status": "insufficient_data",
                }
                continue

            z_ts = z_df["_parsed_ts"].dropna()
            z_dup_cols = ["_zone_clean", "_parsed_ts"] + (
                ["aq_source"] if "aq_source" in z_df.columns else []
            )
            z_dups = int(z_df.loc[z_df["_parsed_ts"].notna()].duplicated(subset=z_dup_cols).sum())
            z_missing_pm25 = (
                int(z_df["pm2_5_current"].isna().sum())
                if "pm2_5_current" in z_df.columns
                else z_rows
            )
            z_neg = (
                int((pd.to_numeric(z_df["pm2_5_current"], errors="coerce") < 0.0).sum())
                if "pm2_5_current" in z_df.columns
                else 0
            )
            z_status = "healthy"
            if z_neg > 0:
                z_status = "critical"
            elif z_dups > 0 or z_missing_pm25 > 0:
                z_status = "warning"

            zone_coverage[zid] = {
                "zone_name": zone.name,
                "row_count": z_rows,
                "distinct_hours": int(z_ts.nunique()),
                "earliest_utc": (
                    z_ts.min().to_pydatetime().astimezone(timezone.utc).isoformat()
                    if not z_ts.empty
                    else None
                ),
                "latest_utc": (
                    z_ts.max().to_pydatetime().astimezone(timezone.utc).isoformat()
                    if not z_ts.empty
                    else None
                ),
                "missing_pm25_count": z_missing_pm25,
                "duplicate_count": z_dups,
                "data_quality_status": z_status,
            }

        if uncovered_zones:
            warnings.append(
                f"{len(uncovered_zones)}/10 configured zones have 0 rows for "
                f"{resolved_source_type}: {uncovered_zones}."
            )

    if errors:
        status = "critical"
    elif warnings:
        status = "warning"
    else:
        status = "healthy"

    return DataQualityResult(
        source_type=resolved_source_type,
        status=status,
        evaluated_at_utc=now_iso,
        total_rows=total_rows,
        distinct_timestamps=distinct_timestamps,
        aq_sources_present=aq_sources_present,
        aq_units_present=aq_units_present,
        earliest_timestamp_utc=earliest_iso,
        latest_timestamp_utc=latest_iso,
        freshness_age_hours=freshness_age_hours,
        is_stale=is_stale,
        missing_required_columns=missing_required,
        duplicate_row_count=duplicate_row_count,
        invalid_timestamp_count=invalid_timestamp_count,
        negative_pm25_count=negative_pm25_count,
        non_finite_pm25_count=non_finite_pm25_count,
        missing_pm25_count=missing_pm25_count,
        missing_target_count=missing_target_count,
        out_of_range_counts=out_of_range_counts,
        missing_value_counts=missing_value_counts,
        missing_value_pct=missing_value_pct,
        zone_coverage=zone_coverage,
        uncovered_zones=uncovered_zones,
        warnings=warnings,
        errors=errors,
    )
