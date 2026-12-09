"""Read-only historical collection health reporting for AirPulse."""

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import tempfile
from typing import Any

from sqlalchemy import Engine, func, inspect, select
from sqlalchemy.orm import Session

from backend.app.config import Settings, get_settings
from backend.app.config.zones import get_all_zones
from backend.app.database.connection import (
    create_db_engine,
    create_session_factory,
    session_scope,
)
from backend.app.database.models import (
    GoldHourlyAirQuality,
    GoldHourlyWeather,
    MedallionRun,
    SilverMeasurement,
    SilverRejectedRecord,
)
from backend.app.features.pipeline import FeatureEngineeringPipeline
from backend.app.ingestion.bronze_storage import read_bronze_json
from backend.app.medallion.bronze_reader import discover_bronze_files, read_bronze_envelope

logger = logging.getLogger(__name__)

_REQUIRED_TABLES = {
    "silver_measurements",
    "silver_rejected_records",
    "gold_hourly_air_quality",
    "gold_hourly_weather",
    "medallion_runs",
}


@dataclass
class CollectionHealthReport:
    """Structured output returned after generating a collection health report."""

    generated_at_utc: datetime
    output_dir: Path | None
    summary: dict[str, Any]
    report_json_path: Path | None
    report_markdown_path: Path | None


def _ensure_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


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


def _safe_pct(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return round((numerator / denominator) * 100.0, 2)


def _compute_hourly_gap_metrics(
    observed_hours: Sequence[datetime],
    *,
    window_start: datetime | None = None,
    window_end: datetime | None = None,
) -> dict[str, Any]:
    """Compute hourly continuity, missing hours, longest streak, and coverage."""
    unique_hours = sorted(
        {
            _ensure_utc(dt).replace(minute=0, second=0, microsecond=0)
            for dt in observed_hours
            if dt is not None
        }
    )
    if not unique_hours and (window_start is None or window_end is None):
        return {
            "expected_hours": 0,
            "actual_hours": 0,
            "missing_hours": 0,
            "longest_missing_streak_hours": 0,
            "coverage_pct": None,
            "earliest_utc": None,
            "latest_utc": None,
        }

    start_hr = _ensure_utc(window_start) if window_start is not None else unique_hours[0]
    end_hr = _ensure_utc(window_end) if window_end is not None else unique_hours[-1]
    assert start_hr is not None and end_hr is not None
    start_hr = start_hr.replace(minute=0, second=0, microsecond=0)
    end_hr = end_hr.replace(minute=0, second=0, microsecond=0)

    if end_hr < start_hr:
        expected_hours = 0
    else:
        expected_hours = int((end_hr - start_hr).total_seconds() // 3600) + 1

    observed_set = {hr for hr in unique_hours if start_hr <= hr <= end_hr}
    actual_hours = len(observed_set)
    missing_hours = max(0, expected_hours - actual_hours)

    longest_streak = 0
    current_streak = 0
    cursor = start_hr
    for _ in range(expected_hours):
        if cursor not in observed_set:
            current_streak += 1
            if current_streak > longest_streak:
                longest_streak = current_streak
        else:
            current_streak = 0
        cursor += timedelta(hours=1)

    return {
        "expected_hours": expected_hours,
        "actual_hours": actual_hours,
        "missing_hours": missing_hours,
        "longest_missing_streak_hours": longest_streak,
        "coverage_pct": _safe_pct(actual_hours, expected_hours),
        "earliest_utc": unique_hours[0].isoformat() if unique_hours else None,
        "latest_utc": unique_hours[-1].isoformat() if unique_hours else None,
    }


def _scan_bronze_volume(bronze_dir: Path) -> dict[str, Any]:
    files = discover_bronze_files(bronze_dir)
    by_source: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"files": 0, "records": 0, "zones": set()}
    )
    by_zone: dict[str, dict[str, int]] = defaultdict(lambda: {"files": 0, "records": 0})
    unreadable_files = 0
    total_records = 0

    for path in files:
        envelope, err = read_bronze_envelope(path)
        if err is not None or envelope is None:
            unreadable_files += 1
            continue
        raw_doc = read_bronze_json(path) or {}
        rec_count = raw_doc.get("record_count")
        if not isinstance(rec_count, int):
            raw = envelope.raw_response
            if isinstance(raw, dict) and isinstance(raw.get("results"), list):
                rec_count = len(raw["results"])
            elif isinstance(raw, dict) and isinstance(raw.get("hourly"), dict):
                hourly = raw["hourly"]
                times = hourly.get("time") or []
                vars_count = max(0, len([k for k in hourly.keys() if k != "time"]))
                rec_count = len(times) * vars_count
            else:
                rec_count = 0

        src_entry = by_source[envelope.source]
        src_entry["files"] += 1
        src_entry["records"] += rec_count
        src_entry["zones"].add(envelope.zone_id)

        by_zone[envelope.zone_id]["files"] += 1
        by_zone[envelope.zone_id]["records"] += rec_count
        total_records += rec_count

    return {
        "files_total": len(files),
        "files_unreadable": unreadable_files,
        "records_total": total_records,
        "by_source": {
            src: {
                "files": data["files"],
                "records": data["records"],
                "zones": sorted(data["zones"]),
            }
            for src, data in sorted(by_source.items())
        },
        "by_zone": {zone: dict(data) for zone, data in sorted(by_zone.items())},
    }


def _scan_ingestion_run_logs(bronze_dir: Path) -> dict[str, Any]:
    run_logs_dir = bronze_dir / "_state" / "run_logs"
    if not run_logs_dir.exists():
        return {
            "run_logs_available": False,
            "runs_logged": 0,
            "failed_runs": None,
            "partial_success_runs": None,
            "http_429_count": None,
            "http_error_count": None,
            "retry_count": None,
            "availability_note": (
                "No persisted ingestion run logs exist under _state/run_logs; "
                "HTTP 429, HTTP error, retry, and failed-run counts are unavailable."
            ),
        }

    log_files = sorted(p for p in run_logs_dir.glob("*.json") if not p.name.startswith(".tmp_"))
    if not log_files:
        return {
            "run_logs_available": False,
            "runs_logged": 0,
            "failed_runs": None,
            "partial_success_runs": None,
            "http_429_count": None,
            "http_error_count": None,
            "retry_count": None,
            "availability_note": (
                "Run logs directory exists but contains no run summaries yet; "
                "HTTP reliability counters are unavailable."
            ),
        }

    runs_logged = 0
    failed_runs = 0
    partial_runs = 0
    http_429 = 0
    http_errors = 0
    retries = 0
    for path in log_files:
        doc = read_bronze_json(path)
        if doc is None:
            continue
        runs_logged += 1
        status = str(doc.get("status") or "")
        if status == "failed":
            failed_runs += 1
        elif status == "partial_success":
            partial_runs += 1
        sources = doc.get("sources") or {}
        if isinstance(sources, dict):
            for src_data in sources.values():
                if isinstance(src_data, dict):
                    http_429 += int(src_data.get("http_429_count") or 0)
                    http_errors += int(src_data.get("http_error_count") or 0)
                    retries += int(src_data.get("retry_count") or 0)

    if runs_logged == 0:
        return {
            "run_logs_available": False,
            "runs_logged": 0,
            "failed_runs": None,
            "partial_success_runs": None,
            "http_429_count": None,
            "http_error_count": None,
            "retry_count": None,
            "availability_note": "Persisted run log files were unreadable; counters unavailable.",
        }

    return {
        "run_logs_available": True,
        "runs_logged": runs_logged,
        "failed_runs": failed_runs,
        "partial_success_runs": partial_runs,
        "http_429_count": http_429,
        "http_error_count": http_errors,
        "retry_count": retries,
        "availability_note": None,
    }


def _collect_silver_and_gold_metrics(
    session: Session,
    *,
    now_utc: datetime,
    stale_threshold_seconds: float,
) -> dict[str, Any]:
    silver_total = int(session.scalar(select(func.count()).select_from(SilverMeasurement)) or 0)
    silver_missing = int(
        session.scalar(
            select(func.count())
            .select_from(SilverMeasurement)
            .where(SilverMeasurement.is_missing.is_(True))
        )
        or 0
    )

    silver_by_source = {
        str(src): int(cnt)
        for src, cnt in session.execute(
            select(SilverMeasurement.source, func.count()).group_by(SilverMeasurement.source)
        )
    }
    silver_by_source_type = {
        str(st): int(cnt)
        for st, cnt in session.execute(
            select(SilverMeasurement.source_type, func.count()).group_by(
                SilverMeasurement.source_type
            )
        )
    }
    silver_by_zone = {
        str(z): int(cnt)
        for z, cnt in session.execute(
            select(SilverMeasurement.zone_id, func.count()).group_by(SilverMeasurement.zone_id)
        )
    }

    medallion_totals_row = session.execute(
        select(
            func.count(),
            func.coalesce(func.sum(MedallionRun.silver_records_processed), 0),
            func.coalesce(func.sum(MedallionRun.silver_records_inserted), 0),
            func.coalesce(func.sum(MedallionRun.silver_records_updated), 0),
            func.coalesce(func.sum(MedallionRun.silver_records_skipped), 0),
            func.coalesce(func.sum(MedallionRun.silver_records_rejected), 0),
        )
    ).one()
    medallion_runs_count = int(medallion_totals_row[0] or 0)
    medallion_processed = int(medallion_totals_row[1] or 0)
    medallion_inserted = int(medallion_totals_row[2] or 0)
    medallion_updated = int(medallion_totals_row[3] or 0)
    medallion_skipped = int(medallion_totals_row[4] or 0)
    medallion_rejected_runs_sum = int(medallion_totals_row[5] or 0)
    medallion_failed_runs = int(
        session.scalar(
            select(func.count())
            .select_from(MedallionRun)
            .where(MedallionRun.status == "failed")
        )
        or 0
    )

    rejected_total = int(
        session.scalar(select(func.count()).select_from(SilverRejectedRecord)) or 0
    )
    rejection_reasons = {
        str(reason): int(cnt)
        for reason, cnt in session.execute(
            select(SilverRejectedRecord.rejection_reason, func.count()).group_by(
                SilverRejectedRecord.rejection_reason
            )
        )
    }

    # Freshness by (source, source_type) and overall
    freshness_by_source: dict[str, dict[str, Any]] = {}
    all_obs_ts: list[datetime] = []
    all_ing_ts: list[datetime] = []
    for src, src_type, max_obs, max_ing in session.execute(
        select(
            SilverMeasurement.source,
            SilverMeasurement.source_type,
            func.max(SilverMeasurement.observed_at_utc),
            func.max(SilverMeasurement.ingestion_timestamp_utc),
        ).group_by(SilverMeasurement.source, SilverMeasurement.source_type)
    ):
        obs_dt = _ensure_utc(max_obs)
        ing_dt = _ensure_utc(max_ing)
        if obs_dt is not None:
            all_obs_ts.append(obs_dt)
        if ing_dt is not None:
            all_ing_ts.append(ing_dt)
        obs_age = round((now_utc - obs_dt).total_seconds(), 2) if obs_dt is not None else None
        ing_age = round((now_utc - ing_dt).total_seconds(), 2) if ing_dt is not None else None
        freshness_by_source[f"{src}:{src_type}"] = {
            "source": src,
            "source_type": src_type,
            "latest_observation_utc": obs_dt.isoformat() if obs_dt else None,
            "latest_ingestion_utc": ing_dt.isoformat() if ing_dt else None,
            "observation_freshness_seconds": obs_age,
            "ingestion_freshness_seconds": ing_age,
            "is_stale_observation": bool(
                obs_age is not None and obs_age > stale_threshold_seconds
            ),
        }

    overall_obs = max(all_obs_ts) if all_obs_ts else None
    overall_ing = max(all_ing_ts) if all_ing_ts else None
    overall_obs_age = (
        round((now_utc - overall_obs).total_seconds(), 2) if overall_obs is not None else None
    )
    overall_ing_age = (
        round((now_utc - overall_ing).total_seconds(), 2) if overall_ing is not None else None
    )

    # Ground PM2.5 row & station/sensor provenance from Silver
    ground_pm25_silver_counts: dict[str, int] = defaultdict(int)
    ground_pm25_stations: dict[str, set[str]] = defaultdict(set)
    ground_pm25_sensors: dict[str, set[str]] = defaultdict(set)
    for zone_id, station_id, sensor_id, cnt in session.execute(
        select(
            SilverMeasurement.zone_id,
            SilverMeasurement.station_id,
            SilverMeasurement.sensor_id,
            func.count(),
        )
        .where(
            SilverMeasurement.source_type == "ground_observation",
            SilverMeasurement.parameter == "pm2_5",
        )
        .group_by(
            SilverMeasurement.zone_id,
            SilverMeasurement.station_id,
            SilverMeasurement.sensor_id,
        )
    ):
        ground_pm25_silver_counts[zone_id] += int(cnt)
        if station_id:
            ground_pm25_stations[zone_id].add(str(station_id))
        if sensor_id:
            ground_pm25_sensors[zone_id].add(str(sensor_id))

    # Gold hourly air quality rows
    gold_aq_rows = session.scalars(select(GoldHourlyAirQuality)).all()
    gold_weather_rows = session.scalars(select(GoldHourlyWeather)).all()

    ground_pm25_hours_by_zone: dict[str, list[datetime]] = defaultdict(list)
    model_pm25_hours_by_zone: dict[str, list[datetime]] = defaultdict(list)
    aq_series_hours: dict[tuple[str, str, str], list[datetime]] = defaultdict(list)
    all_ground_pm25_hours: list[datetime] = []
    all_model_pm25_hours: list[datetime] = []

    for row in gold_aq_rows:
        hr = _ensure_utc(row.hour_utc)
        if hr is None:
            continue
        if row.avg_value is not None:
            aq_series_hours[(row.zone_id, row.source, row.source_type)].append(hr)
        if row.parameter == "pm2_5" and row.avg_value is not None:
            if row.source_type == "ground_observation":
                ground_pm25_hours_by_zone[row.zone_id].append(hr)
                all_ground_pm25_hours.append(hr)
            elif row.source_type == "model_forecast":
                model_pm25_hours_by_zone[row.zone_id].append(hr)
                all_model_pm25_hours.append(hr)

    weather_hours_by_zone: dict[str, set[datetime]] = defaultdict(set)
    weather_rows_by_zone: dict[str, int] = defaultdict(int)
    weather_series_hours: dict[tuple[str, str, str], list[datetime]] = defaultdict(list)
    all_weather_hours: list[datetime] = []
    for row in gold_weather_rows:
        hr = _ensure_utc(row.hour_utc)
        if hr is None:
            continue
        weather_rows_by_zone[row.zone_id] += 1
        if row.avg_value is not None:
            weather_hours_by_zone[row.zone_id].add(hr)
            weather_series_hours[(row.zone_id, row.source, row.source_type)].append(hr)
            all_weather_hours.append(hr)

    ground_window_start = min(all_ground_pm25_hours) if all_ground_pm25_hours else None
    ground_window_end = max(all_ground_pm25_hours) if all_ground_pm25_hours else None

    configured_zones = get_all_zones()
    ground_pm25_by_zone: dict[str, dict[str, Any]] = {}
    zones_without_ground_pm25: list[str] = []

    for zone in configured_zones:
        zid = zone.zone_id
        hrs = ground_pm25_hours_by_zone.get(zid, [])
        gap = _compute_hourly_gap_metrics(
            hrs,
            window_start=ground_window_start,
            window_end=ground_window_end,
        )
        verified = gap["actual_hours"] > 0
        if not verified:
            zones_without_ground_pm25.append(zid)
        ground_pm25_by_zone[zid] = {
            "zone_name": zone.name,
            "has_verified_pm25_coverage": verified,
            "pm25_silver_rows": ground_pm25_silver_counts.get(zid, 0),
            "distinct_observation_hours": gap["actual_hours"],
            "expected_window_hours": gap["expected_hours"],
            "coverage_pct": gap["coverage_pct"],
            "missing_hours": gap["missing_hours"],
            "longest_missing_streak_hours": gap["longest_missing_streak_hours"],
            "earliest_observation_utc": gap["earliest_utc"],
            "latest_observation_utc": gap["latest_utc"],
            "station_ids": sorted(ground_pm25_stations.get(zid, set())),
            "sensor_ids": sorted(ground_pm25_sensors.get(zid, set())),
        }

    model_window_start = min(all_model_pm25_hours) if all_model_pm25_hours else None
    model_window_end = max(all_model_pm25_hours) if all_model_pm25_hours else None
    model_coverage_by_zone: dict[str, dict[str, Any]] = {}

    for zone in configured_zones:
        zid = zone.zone_id
        aq_hrs = sorted(set(model_pm25_hours_by_zone.get(zid, [])))
        wx_hrs = weather_hours_by_zone.get(zid, set())
        matched = sum(1 for hr in aq_hrs if hr in wx_hrs)
        aq_gap = _compute_hourly_gap_metrics(
            aq_hrs,
            window_start=model_window_start,
            window_end=model_window_end,
        )
        all_wx_for_zone = sorted(wx_hrs)
        model_coverage_by_zone[zid] = {
            "zone_name": zone.name,
            "openmeteo_pm25_hourly_rows": len(model_pm25_hours_by_zone.get(zid, [])),
            "openmeteo_pm25_distinct_hours": aq_gap["actual_hours"],
            "openmeteo_pm25_coverage_pct": aq_gap["coverage_pct"],
            "openmeteo_weather_rows": weather_rows_by_zone.get(zid, 0),
            "openmeteo_weather_distinct_hours": len(wx_hrs),
            "weather_join_match_pct": _safe_pct(matched, len(aq_hrs)),
            "earliest_utc": (
                min(aq_hrs + all_wx_for_zone).isoformat() if (aq_hrs or all_wx_for_zone) else None
            ),
            "latest_utc": (
                max(aq_hrs + all_wx_for_zone).isoformat() if (aq_hrs or all_wx_for_zone) else None
            ),
        }

    data_gaps: list[dict[str, Any]] = []
    for (zid, src, src_type), hrs in sorted(aq_series_hours.items()):
        gap = _compute_hourly_gap_metrics(hrs)
        data_gaps.append({"domain": "air_quality", "zone_id": zid, "source": src, "source_type": src_type, **gap})
    for (zid, src, src_type), hrs in sorted(weather_series_hours.items()):
        gap = _compute_hourly_gap_metrics(hrs)
        data_gaps.append({"domain": "weather", "zone_id": zid, "source": src, "source_type": src_type, **gap})

    return {
        "silver": {
            "rows_total": silver_total,
            "missing_rows": silver_missing,
            "rejected_rows": rejected_total,
            "by_source": silver_by_source,
            "by_source_type": silver_by_source_type,
            "by_zone": silver_by_zone,
            "medallion_runs_count": medallion_runs_count,
            "medallion_failed_runs": medallion_failed_runs,
            "medallion_processed_total": medallion_processed,
            "medallion_inserted_total": medallion_inserted,
            "medallion_updated_total": medallion_updated,
            "medallion_duplicates_skipped_total": medallion_skipped,
            "medallion_rejected_total": medallion_rejected_runs_sum,
            "duplicate_skip_ratio": (
                round(medallion_skipped / medallion_processed, 4)
                if medallion_processed > 0
                else None
            ),
            "rejection_reasons": rejection_reasons,
        },
        "gold": {
            "hourly_air_quality_rows": len(gold_aq_rows),
            "hourly_weather_rows": len(gold_weather_rows),
        },
        "ground_pm25_coverage": {
            "zones_with_verified_coverage": len(configured_zones) - len(zones_without_ground_pm25),
            "zones_without_verified_coverage": zones_without_ground_pm25,
            "window_start_utc": ground_window_start.isoformat() if ground_window_start else None,
            "window_end_utc": ground_window_end.isoformat() if ground_window_end else None,
            "by_zone": ground_pm25_by_zone,
        },
        "model_forecast_coverage": {
            "window_start_utc": model_window_start.isoformat() if model_window_start else None,
            "window_end_utc": model_window_end.isoformat() if model_window_end else None,
            "by_zone": model_coverage_by_zone,
        },
        "freshness": {
            "evaluated_at_utc": now_utc.isoformat(),
            "stale_threshold_seconds": stale_threshold_seconds,
            "latest_observation_utc": overall_obs.isoformat() if overall_obs else None,
            "latest_ingestion_utc": overall_ing.isoformat() if overall_ing else None,
            "observation_freshness_seconds": overall_obs_age,
            "ingestion_freshness_seconds": overall_ing_age,
            "is_stale_observation": bool(
                overall_obs_age is not None and overall_obs_age > stale_threshold_seconds
            ),
            "by_source": freshness_by_source,
        },
        "data_gaps": data_gaps,
    }


def _collect_target_yield(
    *,
    engine: Engine,
    settings: Settings,
) -> dict[str, Any]:
    """Compute read-only 3-hour forecasting feature and target yield metrics."""
    pipeline = FeatureEngineeringPipeline(engine=engine, settings=settings)
    result = pipeline.build(drop_missing_target=False, save_outputs=False)
    df = result.dataframe
    horizon = result.metadata["forecast_horizon_hours"]
    target_col = f"target_pm2_5_{horizon}h"

    if df.empty:
        return {
            "forecast_horizon_hours": horizon,
            "total_feature_rows": 0,
            "non_null_target_rows": 0,
            "ground_observation_rows": 0,
            "ground_observation_valid_targets": 0,
            "model_forecast_rows": 0,
            "model_forecast_valid_targets": 0,
            "weather_match_pct": None,
            "missing_lag_counts": {},
            "per_zone": {},
        }

    non_null_mask = df[target_col].notna()
    ground_mask = df["aq_source_type"] == "ground_observation"
    model_mask = df["aq_source_type"] == "model_forecast"

    per_zone: dict[str, dict[str, int]] = {}
    for zone_id in sorted(df["zone_id"].unique().tolist()):
        z_mask = df["zone_id"] == zone_id
        per_zone[zone_id] = {
            "ground_rows": int((z_mask & ground_mask).sum()),
            "ground_valid_targets": int((z_mask & ground_mask & non_null_mask).sum()),
            "model_rows": int((z_mask & model_mask).sum()),
            "model_valid_targets": int((z_mask & model_mask & non_null_mask).sum()),
        }

    lag_cols = [col for col in df.columns if col.startswith("pm2_5_lag_")]
    missing_lag_counts = {col: int(df[col].isna().sum()) for col in lag_cols}
    weather_matched = int(df["weather_source"].notna().sum()) if "weather_source" in df.columns else 0

    return {
        "forecast_horizon_hours": horizon,
        "total_feature_rows": int(len(df)),
        "non_null_target_rows": int(non_null_mask.sum()),
        "ground_observation_rows": int(ground_mask.sum()),
        "ground_observation_valid_targets": int((ground_mask & non_null_mask).sum()),
        "model_forecast_rows": int(model_mask.sum()),
        "model_forecast_valid_targets": int((model_mask & non_null_mask).sum()),
        "weather_match_pct": _safe_pct(weather_matched, int(len(df))),
        "missing_lag_counts": missing_lag_counts,
        "per_zone": per_zone,
    }


def _render_markdown(summary: dict[str, Any]) -> str:
    bronze = summary["volume"]["bronze"]
    silver = summary["volume"]["silver"]
    gold = summary["volume"]["gold"]
    ground = summary["ground_pm25_coverage"]
    model = summary["model_forecast_coverage"]
    freshness = summary["freshness"]
    rel = summary["reliability"]
    ty = summary["target_yield"]

    lines: list[str] = [
        "# AirPulse Collection Health Report",
        "",
        f"- **Generated (UTC):** `{summary['generated_at_utc']}`",
        f"- **Database Initialized:** `{summary['database_initialized']}`",
        "",
        "## 1. Volume Overview",
        f"- **Bronze:** `{bronze['files_total']}` files (`{bronze['files_unreadable']}` unreadable) | `{bronze['records_total']}` reported records",
        f"- **Silver:** `{silver['rows_total']}` rows (`{silver['missing_rows']}` missing) | rejected `{silver['rejected_rows']}` | skipped duplicates `{silver['medallion_duplicates_skipped_total']}`",
        f"- **Gold:** `{gold['hourly_air_quality_rows']}` AQ hourly rows | `{gold['hourly_weather_rows']}` weather hourly rows",
        "",
        "### Source Classification Separation",
        f"- Silver by `source`: `{json.dumps(silver['by_source'])}`",
        f"- Silver by `source_type`: `{json.dumps(silver['by_source_type'])}`",
        "",
        "## 2. Freshness (UTC)",
        f"- **Latest observation (UTC):** `{freshness['latest_observation_utc']}` (`age_seconds={freshness['observation_freshness_seconds']}`)",
        f"- **Latest ingestion (UTC):** `{freshness['latest_ingestion_utc']}` (`age_seconds={freshness['ingestion_freshness_seconds']}`)",
        f"- **Stale observation flag:** `{freshness['is_stale_observation']}`",
        "",
        "## 3. Ground-Observation PM2.5 Coverage (OpenAQ Only)",
        f"- **Zones with at least one ground-observation PM2.5 hour:** `{ground['zones_with_verified_coverage']} / 10`",
        f"- **Zones without any ground-observation PM2.5 hour:** `{', '.join(ground['zones_without_verified_coverage']) or 'None'}`",
        (
            f"- **Zones with at least one valid 3-hour ground target (`target_pm2_5_3h`):** "
            f"`{ground['zones_with_valid_3h_targets']} / 10` "
            f"(`{', '.join(ground['zones_with_valid_3h_targets_ids']) or 'None'}`)"
        ),
        (
            "- **Coverage Interpretation:** Having at least one ground-observation hour does not "
            "imply continuous coverage or forecast readiness; valid 3-hour targets require paired "
            "`t` and `t + 3h` observations."
        ),
        "",
        "| Zone | Has >=1h Ground Obs | Valid 3h Targets | Forecast Target Present | Silver Rows | Distinct Hours | Coverage % | Missing Hours | Longest Gap (h) | Stations |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---|",
    ]

    for zid, info in sorted(ground["by_zone"].items()):
        cov_str = f"{info['coverage_pct']:.1f}%" if info["coverage_pct"] is not None else "N/A"
        lines.append(
            f"| {zid} | {info['has_verified_pm25_coverage']} | "
            f"{info['ground_valid_3h_targets']} | {info['has_valid_3h_targets']} | "
            f"{info['pm25_silver_rows']} | "
            f"{info['distinct_observation_hours']} | {cov_str} | {info['missing_hours']} | "
            f"{info['longest_missing_streak_hours']} | {', '.join(info['station_ids']) or '-'} |"
        )

    lines.extend(
        [
            "",
            "## 4. Model-Generated Coverage (Open-Meteo Only — Separate from Ground Data)",
            "| Zone | AQ PM2.5 Hours | AQ Coverage % | Weather Rows | Weather Hours | Weather Join Match % |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for zid, info in sorted(model["by_zone"].items()):
        aq_cov = (
            f"{info['openmeteo_pm25_coverage_pct']:.1f}%"
            if info["openmeteo_pm25_coverage_pct"] is not None
            else "N/A"
        )
        wx_cov = (
            f"{info['weather_join_match_pct']:.1f}%"
            if info["weather_join_match_pct"] is not None
            else "N/A"
        )
        lines.append(
            f"| {zid} | {info['openmeteo_pm25_distinct_hours']} | {aq_cov} | "
            f"{info['openmeteo_weather_rows']} | {info['openmeteo_weather_distinct_hours']} | {wx_cov} |"
        )

    lines.extend(
        [
            "",
            "## 5. Reliability",
            f"- **Run logs available:** `{rel['run_logs_available']}` (runs logged: `{rel['runs_logged']}`)",
            f"- **HTTP 429 count:** `{rel['http_429_count']}` | **Other HTTP errors:** `{rel['http_error_count']}` | **Retries:** `{rel['retry_count']}` | **Failed ingestion runs:** `{rel['failed_runs']}`",
            f"- **Medallion failed runs:** `{rel['medallion_failed_runs']}` | **Duplicate skip ratio:** `{rel['duplicate_skip_ratio']}`",
            f"- **Silver rejected records:** `{rel['rejected_rows']}` | **Rejection reasons:** `{json.dumps(rel['rejection_reasons'])}`",
        ]
    )
    if rel.get("availability_note"):
        lines.append(f"- **Note:** {rel['availability_note']}")

    lines.extend(
        [
            "",
            "## 6. Three-Hour Forecasting Target Yield (`target_pm2_5_3h`)",
            f"- **Total feature rows:** `{ty['total_feature_rows']}` | **Non-null targets:** `{ty['non_null_target_rows']}`",
            f"- **Ground-observation (`openaq`):** rows=`{ty['ground_observation_rows']}` | valid targets=`{ty['ground_observation_valid_targets']}`",
            f"- **Model-generated (`openmeteo_air_quality`):** rows=`{ty['model_forecast_rows']}` | valid targets=`{ty['model_forecast_valid_targets']}`",
            f"- **Weather join match %:** `{ty['weather_match_pct']}`",
            f"- **Missing lag counts:** `{json.dumps(ty['missing_lag_counts'])}`",
        ]
    )
    return "\n".join(lines) + "\n"


def generate_collection_health_report(
    *,
    engine: Engine | None = None,
    bronze_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    settings: Settings | None = None,
    now_utc: datetime | None = None,
    stale_threshold_seconds: float = 10_800.0,
    save_outputs: bool = True,
) -> CollectionHealthReport:
    """Generate a read-only historical collection health report in JSON and Markdown."""
    resolved_settings = settings or get_settings()
    resolved_bronze = Path(bronze_dir or resolved_settings.bronze_data_dir)
    resolved_now = _ensure_utc(now_utc) or datetime.now(timezone.utc)

    created_engine = engine is None
    active_engine = engine or create_db_engine(resolved_settings.database_url)
    try:
        bronze_volume = _scan_bronze_volume(resolved_bronze)
        run_logs = _scan_ingestion_run_logs(resolved_bronze)

        existing_tables = set(inspect(active_engine).get_table_names())
        db_initialized = _REQUIRED_TABLES.issubset(existing_tables)

        if db_initialized:
            session_factory = create_session_factory(active_engine)
            with session_scope(session_factory) as session:
                db_metrics = _collect_silver_and_gold_metrics(
                    session,
                    now_utc=resolved_now,
                    stale_threshold_seconds=stale_threshold_seconds,
                )
            target_yield = _collect_target_yield(engine=active_engine, settings=resolved_settings)
        else:
            configured_zones = get_all_zones()
            db_metrics = {
                "silver": {
                    "rows_total": 0,
                    "missing_rows": 0,
                    "rejected_rows": 0,
                    "by_source": {},
                    "by_source_type": {},
                    "by_zone": {},
                    "medallion_runs_count": 0,
                    "medallion_failed_runs": 0,
                    "medallion_processed_total": 0,
                    "medallion_inserted_total": 0,
                    "medallion_updated_total": 0,
                    "medallion_duplicates_skipped_total": 0,
                    "medallion_rejected_total": 0,
                    "duplicate_skip_ratio": None,
                    "rejection_reasons": {},
                },
                "gold": {
                    "hourly_air_quality_rows": 0,
                    "hourly_weather_rows": 0,
                },
                "ground_pm25_coverage": {
                    "zones_with_verified_coverage": 0,
                    "zones_without_verified_coverage": [z.zone_id for z in configured_zones],
                    "window_start_utc": None,
                    "window_end_utc": None,
                    "by_zone": {
                        z.zone_id: {
                            "zone_name": z.name,
                            "has_verified_pm25_coverage": False,
                            "pm25_silver_rows": 0,
                            "distinct_observation_hours": 0,
                            "expected_window_hours": 0,
                            "coverage_pct": None,
                            "missing_hours": 0,
                            "longest_missing_streak_hours": 0,
                            "earliest_observation_utc": None,
                            "latest_observation_utc": None,
                            "station_ids": [],
                            "sensor_ids": [],
                        }
                        for z in configured_zones
                    },
                },
                "model_forecast_coverage": {
                    "window_start_utc": None,
                    "window_end_utc": None,
                    "by_zone": {
                        z.zone_id: {
                            "zone_name": z.name,
                            "openmeteo_pm25_hourly_rows": 0,
                            "openmeteo_pm25_distinct_hours": 0,
                            "openmeteo_pm25_coverage_pct": None,
                            "openmeteo_weather_rows": 0,
                            "openmeteo_weather_distinct_hours": 0,
                            "weather_join_match_pct": None,
                            "earliest_utc": None,
                            "latest_utc": None,
                        }
                        for z in configured_zones
                    },
                },
                "freshness": {
                    "evaluated_at_utc": resolved_now.isoformat(),
                    "stale_threshold_seconds": stale_threshold_seconds,
                    "latest_observation_utc": None,
                    "latest_ingestion_utc": None,
                    "observation_freshness_seconds": None,
                    "ingestion_freshness_seconds": None,
                    "is_stale_observation": False,
                    "by_source": {},
                },
                "data_gaps": [],
            }
            target_yield = {
                "forecast_horizon_hours": resolved_settings.forecast_horizon_hours,
                "total_feature_rows": 0,
                "non_null_target_rows": 0,
                "ground_observation_rows": 0,
                "ground_observation_valid_targets": 0,
                "model_forecast_rows": 0,
                "model_forecast_valid_targets": 0,
                "weather_match_pct": None,
                "missing_lag_counts": {},
                "per_zone": {},
            }

        silver_metrics = db_metrics["silver"]
        ground_section = db_metrics["ground_pm25_coverage"]
        per_zone_targets = target_yield.get("per_zone", {})
        target_ready_zone_ids: list[str] = []
        for zid, zone_info in ground_section["by_zone"].items():
            valid_3h = int(per_zone_targets.get(zid, {}).get("ground_valid_targets", 0))
            has_targets = valid_3h > 0
            zone_info["ground_valid_3h_targets"] = valid_3h
            zone_info["has_valid_3h_targets"] = has_targets
            if has_targets:
                target_ready_zone_ids.append(zid)

        ground_section["zones_with_valid_3h_targets"] = len(target_ready_zone_ids)
        ground_section["zones_with_valid_3h_targets_ids"] = sorted(target_ready_zone_ids)

        summary: dict[str, Any] = {
            "generated_at_utc": resolved_now.isoformat(),
            "database_initialized": db_initialized,
            "volume": {
                "bronze": bronze_volume,
                "silver": silver_metrics,
                "gold": db_metrics["gold"],
            },
            "ground_pm25_coverage": ground_section,
            "model_forecast_coverage": db_metrics["model_forecast_coverage"],
            "freshness": db_metrics["freshness"],
            "data_gaps": db_metrics["data_gaps"],
            "reliability": {
                **run_logs,
                "medallion_failed_runs": silver_metrics["medallion_failed_runs"],
                "duplicate_skip_ratio": silver_metrics["duplicate_skip_ratio"],
                "rejected_rows": silver_metrics["rejected_rows"],
                "rejection_reasons": silver_metrics["rejection_reasons"],
            },
            "target_yield": target_yield,
        }

        json_path: Path | None = None
        md_path: Path | None = None
        resolved_out = Path(output_dir or resolved_settings.monitoring_output_dir)
        if save_outputs:
            ts_tag = resolved_now.strftime("%Y%m%dT%H%M%SZ")
            json_path = _atomic_write_text(
                resolved_out / f"collection_health_{ts_tag}.json",
                json.dumps(summary, indent=2) + "\n",
            )
            md_path = _atomic_write_text(
                resolved_out / f"collection_health_{ts_tag}.md",
                _render_markdown(summary),
            )

        return CollectionHealthReport(
            generated_at_utc=resolved_now,
            output_dir=resolved_out if save_outputs else None,
            summary=summary,
            report_json_path=json_path,
            report_markdown_path=md_path,
        )
    finally:
        if created_engine:
            active_engine.dispose()
