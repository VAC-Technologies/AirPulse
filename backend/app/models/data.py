"""Data validation, source-type isolation, feature selection, and embargoed splitting."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

VALID_SOURCE_TYPES: tuple[str, ...] = ("ground_observation", "model_forecast")

_METADATA_COLUMNS: frozenset[str] = frozenset(
    {
        "zone_id",
        "zone_name",
        "timestamp_utc",
        "aq_source",
        "aq_source_type",
        "aq_unit",
        "weather_source",
        "weather_source_type",
    }
)


class ForecastDataError(ValueError):
    """Base error for forecasting dataset validation and preparation."""


class SourceTypeError(ForecastDataError):
    """Raised when source types are invalid or ground/model sources are mixed."""


class InsufficientDataError(ForecastDataError):
    """Raised when insufficient valid observations exist for training or splitting."""


@dataclass
class DataPreparationSummary:
    """Audit summary of dataset validation, cleaning, and provenance."""

    source_type: str
    horizon_hours: int
    total_input_rows: int
    source_filtered_rows: int
    duplicate_rows_dropped: int
    missing_target_rows_dropped: int
    invalid_value_rows_dropped: int
    eligible_rows: int
    distinct_timestamps: int
    zones_present: list[str]
    aq_sources_present: list[str]
    aq_units_present: list[str]
    time_range_start_utc: str | None
    time_range_end_utc: str | None
    missing_feature_counts: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary to a JSON-compatible dictionary."""
        return {
            "source_type": self.source_type,
            "horizon_hours": self.horizon_hours,
            "total_input_rows": self.total_input_rows,
            "source_filtered_rows": self.source_filtered_rows,
            "duplicate_rows_dropped": self.duplicate_rows_dropped,
            "missing_target_rows_dropped": self.missing_target_rows_dropped,
            "invalid_value_rows_dropped": self.invalid_value_rows_dropped,
            "eligible_rows": self.eligible_rows,
            "distinct_timestamps": self.distinct_timestamps,
            "zones_present": self.zones_present,
            "aq_sources_present": self.aq_sources_present,
            "aq_units_present": self.aq_units_present,
            "time_range_start_utc": self.time_range_start_utc,
            "time_range_end_utc": self.time_range_end_utc,
            "missing_feature_counts": self.missing_feature_counts,
            "warnings": self.warnings,
        }


@dataclass
class TimeSplitResult:
    """Chronological train/validation/test split with explicit embargo metadata."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    embargo_hours: int
    embargo_dropped_rows: int
    embargo_dropped_timestamps: int
    train_start_utc: str
    train_end_utc: str
    val_start_utc: str
    val_end_utc: str
    test_start_utc: str
    test_end_utc: str
    train_val_gap_hours: float
    val_test_gap_hours: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize split metadata without row payloads."""
        return {
            "embargo_hours": self.embargo_hours,
            "embargo_dropped_rows": self.embargo_dropped_rows,
            "embargo_dropped_timestamps": self.embargo_dropped_timestamps,
            "train": {
                "rows": int(len(self.train_df)),
                "distinct_timestamps": int(self.train_df["timestamp_utc"].nunique()),
                "start_utc": self.train_start_utc,
                "end_utc": self.train_end_utc,
            },
            "validation": {
                "rows": int(len(self.val_df)),
                "distinct_timestamps": int(self.val_df["timestamp_utc"].nunique()),
                "start_utc": self.val_start_utc,
                "end_utc": self.val_end_utc,
            },
            "test": {
                "rows": int(len(self.test_df)),
                "distinct_timestamps": int(self.test_df["timestamp_utc"].nunique()),
                "start_utc": self.test_start_utc,
                "end_utc": self.test_end_utc,
            },
            "train_val_gap_hours": self.train_val_gap_hours,
            "val_test_gap_hours": self.val_test_gap_hours,
        }


def validate_source_type(source_type: str) -> str:
    """Validate and normalize an AirPulse air-quality source classification."""
    cleaned = str(source_type or "").strip()
    if cleaned not in VALID_SOURCE_TYPES:
        raise SourceTypeError(
            f"Invalid source_type {source_type!r}; expected one of {VALID_SOURCE_TYPES}."
        )
    return cleaned


def split_dataset_by_source_type(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Partition an M4 feature DataFrame strictly by `aq_source_type` without mixing."""
    if "aq_source_type" not in df.columns:
        raise ForecastDataError("Feature dataset is missing required column 'aq_source_type'.")

    present = [
        str(val)
        for val in df["aq_source_type"].dropna().unique().tolist()
        if str(val).strip()
    ]
    for st in present:
        validate_source_type(st)

    partitions: dict[str, pd.DataFrame] = {}
    for st in VALID_SOURCE_TYPES:
        subset = df[df["aq_source_type"] == st].copy()
        if not subset.empty:
            partitions[st] = subset.reset_index(drop=True)
    return partitions


def prepare_forecasting_dataset(
    df: pd.DataFrame,
    *,
    source_type: str,
    horizon_hours: int = 3,
    expected_unit: str | None = "ug/m3",
    require_pre_filtered: bool = False,
) -> tuple[pd.DataFrame, DataPreparationSummary]:
    """Validate, filter strictly by source_type, deduplicate, and clean target rows."""
    resolved_source_type = validate_source_type(source_type)
    if horizon_hours <= 0:
        raise ForecastDataError("horizon_hours must be positive.")

    target_col = f"target_pm2_5_{horizon_hours}h"
    required_cols = {"zone_id", "timestamp_utc", "aq_source_type", "pm2_5_current", target_col}
    missing_required = sorted(col for col in required_cols if col not in df.columns)
    if missing_required:
        raise ForecastDataError(
            f"Feature dataset is missing required columns: {missing_required}"
        )

    total_input_rows = int(len(df))
    warnings: list[str] = []

    present_source_types = {
        str(val)
        for val in df["aq_source_type"].dropna().unique().tolist()
        if str(val).strip()
    }
    if require_pre_filtered and (
        len(present_source_types) > 1
        or (present_source_types and present_source_types != {resolved_source_type})
    ):
        raise SourceTypeError(
            f"Expected dataset exclusively of source_type={resolved_source_type!r}, "
            f"found {sorted(present_source_types)}."
        )

    scoped = df[df["aq_source_type"] == resolved_source_type].copy()
    source_filtered_rows = int(len(scoped))
    if scoped.empty:
        summary = DataPreparationSummary(
            source_type=resolved_source_type,
            horizon_hours=horizon_hours,
            total_input_rows=total_input_rows,
            source_filtered_rows=0,
            duplicate_rows_dropped=0,
            missing_target_rows_dropped=0,
            invalid_value_rows_dropped=0,
            eligible_rows=0,
            distinct_timestamps=0,
            zones_present=[],
            aq_sources_present=[],
            aq_units_present=[],
            time_range_start_utc=None,
            time_range_end_utc=None,
            missing_feature_counts={},
            warnings=[f"No rows available for source_type={resolved_source_type!r}."],
        )
        return scoped, summary

    if "aq_unit" in scoped.columns:
        units = sorted(
            {str(u).strip() for u in scoped["aq_unit"].dropna().tolist() if str(u).strip()}
        )
        if len(units) > 1:
            raise ForecastDataError(
                f"Incompatible air-quality units in source_type={resolved_source_type!r}: {units}."
            )
        if expected_unit is not None and units and units != [expected_unit]:
            raise ForecastDataError(
                f"Expected aq_unit={expected_unit!r} for {resolved_source_type!r}, found {units}."
            )

    scoped["timestamp_utc"] = pd.to_datetime(scoped["timestamp_utc"], utc=True, errors="coerce")
    invalid_meta_mask = scoped["timestamp_utc"].isna() | scoped["zone_id"].isna()
    invalid_meta_count = int(invalid_meta_mask.sum())
    if invalid_meta_count > 0:
        warnings.append(f"Dropped {invalid_meta_count} rows with invalid timestamp_utc or zone_id.")
        scoped = scoped.loc[~invalid_meta_mask].copy()

    scoped["zone_id"] = scoped["zone_id"].astype(str).str.strip()

    sort_cols = ["timestamp_utc", "zone_id"]
    dedup_subset = ["zone_id", "timestamp_utc"]
    if "aq_source" in scoped.columns:
        scoped["aq_source"] = scoped["aq_source"].astype(str).str.strip()
        sort_cols.append("aq_source")
        dedup_subset.append("aq_source")

    scoped = scoped.sort_values(sort_cols, kind="mergesort")
    before_dedup = int(len(scoped))
    scoped = scoped.drop_duplicates(subset=dedup_subset, keep="last").reset_index(drop=True)
    duplicate_rows_dropped = before_dedup - int(len(scoped))
    if duplicate_rows_dropped > 0:
        warnings.append(f"Removed {duplicate_rows_dropped} duplicate (zone_id, timestamp_utc) rows.")

    scoped[target_col] = pd.to_numeric(scoped[target_col], errors="coerce")
    scoped["pm2_5_current"] = pd.to_numeric(scoped["pm2_5_current"], errors="coerce")

    missing_target_mask = scoped[target_col].isna()
    missing_target_rows_dropped = int(missing_target_mask.sum())
    scoped = scoped.loc[~missing_target_mask].copy()

    invalid_val_mask = (
        scoped["pm2_5_current"].isna()
        | ~np.isfinite(scoped["pm2_5_current"])
        | ~np.isfinite(scoped[target_col])
        | (scoped["pm2_5_current"] < 0.0)
        | (scoped[target_col] < 0.0)
    )
    invalid_value_rows_dropped = int(invalid_val_mask.sum()) + invalid_meta_count
    if int(invalid_val_mask.sum()) > 0:
        warnings.append(
            f"Dropped {int(invalid_val_mask.sum())} rows with missing/negative/non-finite PM2.5 values."
        )
    scoped = (
        scoped.loc[~invalid_val_mask]
        .sort_values(sort_cols, kind="mergesort")
        .reset_index(drop=True)
    )

    candidate_cols = [
        col
        for col in scoped.columns
        if col not in _METADATA_COLUMNS and not col.startswith("target_")
    ]
    missing_feature_counts = {
        col: int(scoped[col].isna().sum()) for col in candidate_cols
    }

    zones_present = sorted(scoped["zone_id"].unique().tolist()) if not scoped.empty else []
    aq_sources_present = (
        sorted(scoped["aq_source"].dropna().unique().tolist())
        if "aq_source" in scoped.columns and not scoped.empty
        else []
    )
    aq_units_present = (
        sorted(scoped["aq_unit"].dropna().unique().tolist())
        if "aq_unit" in scoped.columns and not scoped.empty
        else []
    )
    distinct_timestamps = int(scoped["timestamp_utc"].nunique()) if not scoped.empty else 0
    start_iso = scoped["timestamp_utc"].min().isoformat() if not scoped.empty else None
    end_iso = scoped["timestamp_utc"].max().isoformat() if not scoped.empty else None

    summary = DataPreparationSummary(
        source_type=resolved_source_type,
        horizon_hours=horizon_hours,
        total_input_rows=total_input_rows,
        source_filtered_rows=source_filtered_rows,
        duplicate_rows_dropped=duplicate_rows_dropped,
        missing_target_rows_dropped=missing_target_rows_dropped,
        invalid_value_rows_dropped=invalid_value_rows_dropped,
        eligible_rows=int(len(scoped)),
        distinct_timestamps=distinct_timestamps,
        zones_present=zones_present,
        aq_sources_present=aq_sources_present,
        aq_units_present=aq_units_present,
        time_range_start_utc=start_iso,
        time_range_end_utc=end_iso,
        missing_feature_counts=missing_feature_counts,
        warnings=warnings,
    )
    return scoped, summary


def select_training_features(
    train_df: pd.DataFrame,
    *,
    horizon_hours: int = 3,
) -> tuple[list[str], list[str], list[str]]:
    """Select available categorical and numeric features strictly from the training split."""
    if train_df.empty:
        raise InsufficientDataError("Training split is empty; cannot select features.")

    target_col = f"target_pm2_5_{horizon_hours}h"
    categorical_features: list[str] = ["zone_id"] if "zone_id" in train_df.columns else []
    numeric_features: list[str] = []

    for col in train_df.columns:
        if col in _METADATA_COLUMNS or col == target_col or col.startswith("target_"):
            continue
        series = pd.to_numeric(train_df[col], errors="coerce")
        if series.notna().any():
            numeric_features.append(col)

    if "pm2_5_current" not in numeric_features:
        raise ForecastDataError("Required feature 'pm2_5_current' has no valid values in train split.")

    all_features = [*categorical_features, *numeric_features]
    return all_features, categorical_features, numeric_features


def chronological_train_val_test_split(
    df: pd.DataFrame,
    *,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    embargo_hours: int = 3,
    horizon_hours: int = 3,
) -> TimeSplitResult:
    """Split a cleaned feature DataFrame chronologically with >= embargo_hours gaps."""
    if embargo_hours < horizon_hours:
        raise ValueError(
            f"embargo_hours ({embargo_hours}) must be >= horizon_hours ({horizon_hours}) "
            "to prevent target leakage across split boundaries."
        )
    if not (0.0 < train_ratio < 1.0) or not (0.0 < val_ratio < 1.0) or (train_ratio + val_ratio >= 1.0):
        raise ValueError("train_ratio and val_ratio must be positive and sum to < 1.0.")
    if df.empty:
        raise InsufficientDataError("Cannot perform chronological split on an empty dataset.")

    ordered = df.sort_values(["timestamp_utc", "zone_id"], kind="mergesort").reset_index(drop=True)
    unique_ts = sorted(ordered["timestamp_utc"].unique().tolist())
    n_ts = len(unique_ts)
    if n_ts < 3:
        raise InsufficientDataError(
            f"At least 3 distinct timestamps are required for train/val/test split; got {n_ts}."
        )

    embargo_td = pd.Timedelta(hours=embargo_hours)
    ideal_train_count = max(1, int(round(n_ts * train_ratio)))
    candidate_train_indices = sorted(
        range(0, n_ts - 2),
        key=lambda idx: abs((idx + 1) - ideal_train_count),
    )

    chosen_boundaries: tuple[list[pd.Timestamp], list[pd.Timestamp], list[pd.Timestamp]] | None = None
    for train_end_idx in candidate_train_indices:
        t_train_end = unique_ts[train_end_idx]
        after_train = [ts for ts in unique_ts if ts >= t_train_end + embargo_td]
        if len(after_train) < 2:
            continue

        remaining_share = val_ratio / (1.0 - train_ratio)
        ideal_val_count = max(1, int(round(len(after_train) * remaining_share)))
        candidate_val_indices = sorted(
            range(0, len(after_train) - 1),
            key=lambda idx: abs((idx + 1) - ideal_val_count),
        )
        for val_end_idx in candidate_val_indices:
            t_val_end = after_train[val_end_idx]
            test_ts = [ts for ts in after_train if ts >= t_val_end + embargo_td]
            if test_ts:
                train_ts = unique_ts[: train_end_idx + 1]
                val_ts = after_train[: val_end_idx + 1]
                chosen_boundaries = (train_ts, val_ts, test_ts)
                break
        if chosen_boundaries is not None:
            break

    if chosen_boundaries is None:
        span_hours = (unique_ts[-1] - unique_ts[0]).total_seconds() / 3600.0
        raise InsufficientDataError(
            f"Insufficient temporal span ({span_hours:.1f}h across {n_ts} distinct timestamps) "
            f"to create non-empty train, validation, and test partitions separated by {embargo_hours}h embargoes."
        )

    train_ts, val_ts, test_ts = chosen_boundaries
    train_set = set(train_ts)
    val_set = set(val_ts)
    test_set = set(test_ts)

    train_df = ordered[ordered["timestamp_utc"].isin(train_set)].reset_index(drop=True)
    val_df = ordered[ordered["timestamp_utc"].isin(val_set)].reset_index(drop=True)
    test_df = ordered[ordered["timestamp_utc"].isin(test_set)].reset_index(drop=True)

    train_val_gap = (val_ts[0] - train_ts[-1]).total_seconds() / 3600.0
    val_test_gap = (test_ts[0] - val_ts[-1]).total_seconds() / 3600.0
    if train_val_gap < embargo_hours - 1e-9 or val_test_gap < embargo_hours - 1e-9:
        raise AssertionError("Embargo invariant violated during chronological splitting.")

    embargo_dropped_timestamps = n_ts - (len(train_ts) + len(val_ts) + len(test_ts))
    embargo_dropped_rows = int(len(ordered)) - (
        int(len(train_df)) + int(len(val_df)) + int(len(test_df))
    )

    return TimeSplitResult(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        embargo_hours=embargo_hours,
        embargo_dropped_rows=embargo_dropped_rows,
        embargo_dropped_timestamps=embargo_dropped_timestamps,
        train_start_utc=pd.Timestamp(train_ts[0]).isoformat(),
        train_end_utc=pd.Timestamp(train_ts[-1]).isoformat(),
        val_start_utc=pd.Timestamp(val_ts[0]).isoformat(),
        val_end_utc=pd.Timestamp(val_ts[-1]).isoformat(),
        test_start_utc=pd.Timestamp(test_ts[0]).isoformat(),
        test_end_utc=pd.Timestamp(test_ts[-1]).isoformat(),
        train_val_gap_hours=round(train_val_gap, 4),
        val_test_gap_hours=round(val_test_gap, 4),
    )
