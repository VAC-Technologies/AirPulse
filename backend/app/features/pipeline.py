"""Leakage-free feature engineering pipeline for 3-hour PM2.5 forecasting.

Irregular timestamps and missing hours handling:
- For each independent `(zone_id, aq_source, aq_source_type, aq_unit)` series,
  observations are sorted chronologically and reindexed onto an exact 1-hour
  UTC grid WITHOUT forward-filling or interpolation.
- Lagged features (`t - k hours`), trailing rolling means (`[t - (w-1)h .. t]`),
  and the forecast target (`t + horizon_hours`) are computed on that exact
  hourly grid, then filtered back to actual observed timestamps `t`.
- Missing hours or null `pm2_5` measurements remain `NaN`; neither features nor
  targets are fabricated or backfilled.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import tempfile
from typing import Any

import pandas as pd
from sqlalchemy import Engine

from backend.app.config import Settings, get_settings
from backend.app.database.connection import (
    create_db_engine,
    create_session_factory,
    session_scope,
)
from backend.app.database.repositories import (
    fetch_gold_hourly_air_quality,
    fetch_gold_hourly_weather,
)

logger = logging.getLogger(__name__)

_IST_TZ = "Asia/Kolkata"


class AmbiguousWeatherSourceError(ValueError):
    """Raised when multiple weather sources exist without an unambiguous selection."""


@dataclass
class FeatureBuildResult:
    """Structured outcome returned by FeatureEngineeringPipeline."""

    generated_at_utc: datetime
    output_csv_path: Path | None
    metadata_json_path: Path | None
    dataframe: pd.DataFrame
    metadata: dict[str, Any]


def _to_utc_ts(dt: datetime) -> pd.Timestamp:
    if dt.tzinfo is None:
        return pd.Timestamp(dt.replace(tzinfo=timezone.utc))
    return pd.Timestamp(dt.astimezone(timezone.utc))


def _atomic_write_text(target_path: Path, content: str) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_path.parent,
            prefix=".tmp_",
            suffix=target_path.suffix,
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
        return target_path
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _gold_aq_to_frame(rows: Sequence[Any]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(
            columns=[
                "zone_id",
                "zone_name",
                "hour_utc",
                "parameter",
                "unit",
                "source",
                "source_type",
                "avg_value",
            ]
        )
    return pd.DataFrame(
        [
            {
                "zone_id": r.zone_id,
                "zone_name": r.zone_name,
                "hour_utc": _to_utc_ts(r.hour_utc),
                "parameter": r.parameter,
                "unit": r.unit,
                "source": r.source,
                "source_type": r.source_type,
                "avg_value": r.avg_value,
            }
            for r in rows
        ]
    )


def _gold_weather_to_frame(rows: Sequence[Any]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(
            columns=[
                "zone_id",
                "hour_utc",
                "parameter",
                "unit",
                "source",
                "source_type",
                "avg_value",
            ]
        )
    return pd.DataFrame(
        [
            {
                "zone_id": r.zone_id,
                "hour_utc": _to_utc_ts(r.hour_utc),
                "parameter": r.parameter,
                "unit": r.unit,
                "source": r.source,
                "source_type": r.source_type,
                "avg_value": r.avg_value,
            }
            for r in rows
        ]
    )


def _resolve_weather_frame(
    weather_df: pd.DataFrame,
    *,
    weather_source: str | None = None,
    weather_source_priority: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Select an unambiguous weather source per (zone_id, hour_utc) or raise."""
    valid_weather = weather_df.dropna(subset=["avg_value"]).copy()
    if valid_weather.empty:
        return pd.DataFrame(), []

    valid_weather["hour_utc"] = pd.to_datetime(valid_weather["hour_utc"], utc=True)

    if weather_source is not None:
        valid_weather = valid_weather[valid_weather["source"] == weather_source].copy()
        if valid_weather.empty:
            return pd.DataFrame(), []

    # Deduplicate exact (zone_id, hour_utc, parameter, source, source_type, unit) entries
    dedup_cols = ["zone_id", "hour_utc", "parameter", "source", "source_type", "unit"]
    valid_weather = valid_weather.sort_values(dedup_cols, kind="mergesort").drop_duplicates(
        subset=dedup_cols,
        keep="last",
    )

    priority_rank: dict[str, int] = {}
    if weather_source_priority:
        for idx, src in enumerate(weather_source_priority):
            cleaned = str(src).strip()
            if cleaned and cleaned not in priority_rank:
                priority_rank[cleaned] = idx

    resolved_chunks: list[pd.DataFrame] = []
    for (zone_id, hour_utc), grp in valid_weather.groupby(["zone_id", "hour_utc"], sort=True):
        distinct_pairs = sorted(
            {(str(row["source"]), str(row["source_type"])) for _, row in grp.iterrows()}
        )
        if len(distinct_pairs) == 1:
            selected_source, selected_type = distinct_pairs[0]
        else:
            ranked = [
                (priority_rank[src], src, src_type)
                for src, src_type in distinct_pairs
                if src in priority_rank
            ]
            if not ranked:
                pair_labels = ", ".join(f"{src} ({st})" for src, st in distinct_pairs)
                raise AmbiguousWeatherSourceError(
                    f"Ambiguous weather sources for zone={zone_id!r} at {hour_utc.isoformat()}: "
                    f"[{pair_labels}]. Specify weather_source or weather_source_priority."
                )
            min_rank = min(item[0] for item in ranked)
            top_matches = [item for item in ranked if item[0] == min_rank]
            if len(top_matches) > 1:
                pair_labels = ", ".join(f"{src} ({st})" for _, src, st in top_matches)
                raise AmbiguousWeatherSourceError(
                    f"Ambiguous weather source classification tie for zone={zone_id!r} at "
                    f"{hour_utc.isoformat()}: [{pair_labels}]."
                )
            _, selected_source, selected_type = top_matches[0]

        chosen = grp[
            (grp["source"] == selected_source) & (grp["source_type"] == selected_type)
        ].copy()
        # Guard against incompatible units for the same parameter within one source
        unit_counts = chosen.groupby("parameter")["unit"].nunique()
        conflicting_params = unit_counts[unit_counts > 1].index.tolist()
        if conflicting_params:
            raise AmbiguousWeatherSourceError(
                f"Incompatible weather units for zone={zone_id!r} at {hour_utc.isoformat()} "
                f"from {selected_source}: {conflicting_params}."
            )
        resolved_chunks.append(chosen)

    if not resolved_chunks:
        return pd.DataFrame(), []

    resolved_df = pd.concat(resolved_chunks, ignore_index=True)
    weather_pivot = resolved_df.pivot_table(
        index=["zone_id", "hour_utc"],
        columns="parameter",
        values="avg_value",
        aggfunc="first",
    ).reset_index()
    weather_cols = sorted(
        col for col in weather_pivot.columns if col not in ("zone_id", "hour_utc")
    )
    weather_meta = (
        resolved_df.drop_duplicates(subset=["zone_id", "hour_utc"], keep="first")[
            ["zone_id", "hour_utc", "source", "source_type"]
        ]
        .rename(
            columns={
                "source": "weather_source",
                "source_type": "weather_source_type",
            }
        )
    )
    weather_joined = weather_pivot.merge(
        weather_meta,
        on=["zone_id", "hour_utc"],
        how="left",
    ).rename(columns={"hour_utc": "timestamp_utc"})
    return weather_joined, weather_cols


def build_features_from_frames(
    aq_df: pd.DataFrame,
    weather_df: pd.DataFrame | None = None,
    *,
    horizon_hours: int = 3,
    lag_hours: Sequence[int] = (1, 2, 3, 6, 12),
    rolling_windows: Sequence[int] = (3, 6, 12),
    drop_missing_target: bool = False,
    weather_source: str | None = None,
    weather_source_priority: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Build a leakage-free time-aligned feature DataFrame from Gold AQ & weather frames.

    Each `(zone_id, source, source_type, unit)` PM2.5 series is isolated and
    evaluated on an exact 1-hour UTC grid so missing hours never corrupt lags,
    rolling means, or the `+horizon_hours` target.
    """
    if horizon_hours <= 0:
        raise ValueError("horizon_hours must be positive.")

    target_col = f"target_pm2_5_{horizon_hours}h"
    sorted_lags = tuple(sorted({int(k) for k in lag_hours if int(k) > 0}))
    sorted_windows = tuple(sorted({int(w) for w in rolling_windows if int(w) > 0}))

    base_columns = [
        "zone_id",
        "zone_name",
        "timestamp_utc",
        "aq_source",
        "aq_source_type",
        "aq_unit",
        "hour",
        "day",
        "month",
        "weekday",
        "is_weekend",
        "pm2_5_current",
        *[f"pm2_5_lag_{k}h" for k in sorted_lags],
        *[f"pm2_5_rolling_mean_{w}h" for w in sorted_windows],
        target_col,
    ]

    if aq_df.empty:
        return pd.DataFrame(columns=base_columns)

    pm25_df = aq_df[aq_df["parameter"] == "pm2_5"].copy()
    if pm25_df.empty:
        return pd.DataFrame(columns=base_columns)

    pm25_df["hour_utc"] = pd.to_datetime(pm25_df["hour_utc"], utc=True)
    # Deduplicate any duplicate timestamps deterministically within each source bucket
    pm25_df = pm25_df.sort_values(
        ["zone_id", "source", "source_type", "unit", "hour_utc"],
        kind="mergesort",
    ).drop_duplicates(
        subset=["zone_id", "source", "source_type", "unit", "hour_utc"],
        keep="last",
    )

    zone_frames: list[pd.DataFrame] = []
    grouped = pm25_df.groupby(["zone_id", "source", "source_type", "unit"], sort=True)
    for (zone_id, source, source_type, unit), grp in grouped:
        ordered = grp.sort_values("hour_utc")
        zone_name = str(ordered["zone_name"].iloc[-1])
        observed_hours = ordered["hour_utc"]

        full_grid = pd.date_range(
            start=observed_hours.iloc[0],
            end=observed_hours.iloc[-1],
            freq="1h",
            tz="UTC",
        )
        series = pd.Series(
            ordered["avg_value"].to_numpy(dtype="float64"),
            index=pd.DatetimeIndex(observed_hours),
        )
        grid_series = series.reindex(full_grid)

        grid_frame = pd.DataFrame({"timestamp_utc": full_grid})
        grid_frame["zone_id"] = zone_id
        grid_frame["zone_name"] = zone_name
        grid_frame["aq_source"] = source
        grid_frame["aq_source_type"] = source_type
        grid_frame["aq_unit"] = unit
        grid_frame["pm2_5_current"] = grid_series.to_numpy(dtype="float64")

        for lag in sorted_lags:
            grid_frame[f"pm2_5_lag_{lag}h"] = grid_series.shift(lag).to_numpy(dtype="float64")

        for window in sorted_windows:
            grid_frame[f"pm2_5_rolling_mean_{window}h"] = (
                grid_series.rolling(window=window, min_periods=1)
                .mean()
                .to_numpy(dtype="float64")
            )

        grid_frame[target_col] = grid_series.shift(-horizon_hours).to_numpy(dtype="float64")

        # Retain only timestamps actually present in Gold (do not emit gap rows)
        actual_mask = grid_frame["timestamp_utc"].isin(set(observed_hours))
        zone_frames.append(grid_frame.loc[actual_mask].copy())

    if not zone_frames:
        return pd.DataFrame(columns=base_columns)

    result = pd.concat(zone_frames, ignore_index=True)

    # Local Bengaluru time features derived strictly from timestamp_utc
    ist_ts = result["timestamp_utc"].dt.tz_convert(_IST_TZ)
    result["hour"] = ist_ts.dt.hour.astype(int)
    result["day"] = ist_ts.dt.day.astype(int)
    result["month"] = ist_ts.dt.month.astype(int)
    result["weekday"] = ist_ts.dt.weekday.astype(int)
    result["is_weekend"] = (result["weekday"] >= 5).astype(int)

    # Align available weather features strictly on (zone_id, timestamp_utc) without leakage
    weather_cols: list[str] = []
    if weather_df is not None and not weather_df.empty:
        weather_joined, weather_cols = _resolve_weather_frame(
            weather_df,
            weather_source=weather_source,
            weather_source_priority=weather_source_priority,
        )
        if not weather_joined.empty and weather_cols:
            result = result.merge(weather_joined, on=["zone_id", "timestamp_utc"], how="left")

    if drop_missing_target:
        result = result.dropna(subset=[target_col]).reset_index(drop=True)

    ordered_cols = [
        "zone_id",
        "zone_name",
        "timestamp_utc",
        "aq_source",
        "aq_source_type",
        "aq_unit",
        *(["weather_source", "weather_source_type"] if weather_cols else []),
        "hour",
        "day",
        "month",
        "weekday",
        "is_weekend",
        "pm2_5_current",
        *[f"pm2_5_lag_{k}h" for k in sorted_lags],
        *[f"pm2_5_rolling_mean_{w}h" for w in sorted_windows],
        *weather_cols,
        target_col,
    ]
    result = result[ordered_cols].sort_values(
        ["zone_id", "aq_source", "aq_source_type", "aq_unit", "timestamp_utc"]
    ).reset_index(drop=True)
    return result


class FeatureEngineeringPipeline:
    """Reads Gold tables and builds reproducible M4 feature datasets."""

    def __init__(
        self,
        *,
        engine: Engine | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.engine = engine or create_db_engine(self.settings.database_url)
        self.session_factory = create_session_factory(self.engine)

    def build(
        self,
        *,
        output_dir: str | Path | None = None,
        sources: Sequence[str] | None = None,
        source_types: Sequence[str] | None = None,
        zones: Sequence[str] | None = None,
        horizon_hours: int | None = None,
        lag_hours: Sequence[int] | None = None,
        rolling_windows: Sequence[int] | None = None,
        drop_missing_target: bool = False,
        weather_source: str | None = None,
        weather_source_priority: Sequence[str] | None = None,
        save_outputs: bool = True,
    ) -> FeatureBuildResult:
        """Query Gold tables, engineer features, and optionally save CSV + metadata."""
        resolved_horizon = (
            horizon_hours if horizon_hours is not None else self.settings.forecast_horizon_hours
        )
        resolved_lags = (
            tuple(lag_hours) if lag_hours is not None else self.settings.feature_lag_hours
        )
        resolved_windows = (
            tuple(rolling_windows)
            if rolling_windows is not None
            else self.settings.feature_rolling_windows
        )
        resolved_weather_source = (
            weather_source if weather_source is not None else self.settings.weather_source
        )
        resolved_weather_priority = (
            tuple(weather_source_priority)
            if weather_source_priority is not None
            else self.settings.weather_source_priority
        )

        with session_scope(self.session_factory) as session:
            aq_rows = fetch_gold_hourly_air_quality(
                session,
                sources=sources,
                source_types=source_types,
                zones=zones,
                parameters=["pm2_5"],
            )
            weather_rows = fetch_gold_hourly_weather(
                session,
                sources=[resolved_weather_source] if resolved_weather_source else None,
                zones=zones,
            )

        aq_df = _gold_aq_to_frame(aq_rows)
        weather_df = _gold_weather_to_frame(weather_rows)

        features_df = build_features_from_frames(
            aq_df,
            weather_df,
            horizon_hours=resolved_horizon,
            lag_hours=resolved_lags,
            rolling_windows=resolved_windows,
            drop_missing_target=drop_missing_target,
            weather_source=resolved_weather_source,
            weather_source_priority=resolved_weather_priority,
        )

        target_col = f"target_pm2_5_{resolved_horizon}h"
        generated_at = datetime.now(timezone.utc)
        target_non_null = (
            int(features_df[target_col].notna().sum()) if target_col in features_df else 0
        )

        metadata: dict[str, Any] = {
            "generated_at_utc": generated_at.isoformat(),
            "forecast_horizon_hours": resolved_horizon,
            "lag_hours": list(resolved_lags),
            "rolling_windows": list(resolved_windows),
            "drop_missing_target": drop_missing_target,
            "weather_source_filter": resolved_weather_source,
            "weather_source_priority": list(resolved_weather_priority),
            "row_count": int(len(features_df)),
            "target_non_null_count": target_non_null,
            "columns": list(features_df.columns),
            "zones_present": (
                sorted(features_df["zone_id"].unique().tolist())
                if not features_df.empty
                else []
            ),
            "aq_sources_present": (
                sorted(features_df["aq_source"].unique().tolist())
                if not features_df.empty
                else []
            ),
            "aq_source_types_present": (
                sorted(features_df["aq_source_type"].unique().tolist())
                if not features_df.empty
                else []
            ),
            "weather_sources_present": (
                sorted(features_df["weather_source"].dropna().unique().tolist())
                if "weather_source" in features_df.columns and not features_df.empty
                else []
            ),
        }

        csv_path: Path | None = None
        meta_path: Path | None = None
        if save_outputs:
            resolved_out = Path(output_dir or self.settings.features_output_dir)
            csv_path = resolved_out / f"pm25_{resolved_horizon}h_features.csv"
            meta_path = resolved_out / f"pm25_{resolved_horizon}h_features_metadata.json"

            export_df = features_df.copy()
            if not export_df.empty:
                export_df["timestamp_utc"] = export_df["timestamp_utc"].dt.strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                )
            _atomic_write_text(csv_path, export_df.to_csv(index=False))
            _atomic_write_text(meta_path, json.dumps(metadata, indent=2) + "\n")

        logger.info(
            "Built feature dataset: rows=%d, valid_targets=%d, columns=%d",
            len(features_df),
            target_non_null,
            len(features_df.columns),
        )
        return FeatureBuildResult(
            generated_at_utc=generated_at,
            output_csv_path=csv_path,
            metadata_json_path=meta_path,
            dataframe=features_df,
            metadata=metadata,
        )


def build_feature_dataset(
    *,
    engine: Engine | None = None,
    output_dir: str | Path | None = None,
    sources: Sequence[str] | None = None,
    source_types: Sequence[str] | None = None,
    zones: Sequence[str] | None = None,
    horizon_hours: int | None = None,
    drop_missing_target: bool = False,
    weather_source: str | None = None,
    weather_source_priority: Sequence[str] | None = None,
    save_outputs: bool = True,
    settings: Settings | None = None,
) -> FeatureBuildResult:
    """Convenience entrypoint to build the M4 PM2.5 forecasting feature dataset."""
    pipeline = FeatureEngineeringPipeline(engine=engine, settings=settings)
    return pipeline.build(
        output_dir=output_dir,
        sources=sources,
        source_types=source_types,
        zones=zones,
        horizon_hours=horizon_hours,
        drop_missing_target=drop_missing_target,
        weather_source=weather_source,
        weather_source_priority=weather_source_priority,
        save_outputs=save_outputs,
    )
