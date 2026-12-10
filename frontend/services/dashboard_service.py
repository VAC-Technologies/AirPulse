"""Dashboard data shaping and integrity helpers sitting above AirPulseAPIClient."""

from typing import Any

import pandas as pd

from frontend.utils.data_validation import (
    records_to_parameter_frame,
    validate_source_type,
)


def extract_overview_kpis(
    *,
    observations_payload: dict[str, Any] | None,
    coverage_payload: dict[str, Any] | None,
    source_type: str,
) -> dict[str, Any]:
    """Derive latest PM2.5, PM10, temperature, humidity, wind, and zone coverage cleanly."""
    validated_st = validate_source_type(source_type)
    cov_src = ((coverage_payload or {}).get("sources") or {}).get(validated_st) or {}
    covered_zones = cov_src.get("covered_zones_count")
    total_zones = (coverage_payload or {}).get("total_configured_zones", 10)

    src_obs = ((observations_payload or {}).get("sources") or {}).get(validated_st) or {}
    latest_by_zone = src_obs.get("latest_by_zone") or {}

    pm25_points = [
        z_data["pm2_5"]
        for z_data in latest_by_zone.values()
        if isinstance(z_data, dict) and z_data.get("pm2_5") is not None
    ]
    pm10_points = [
        z_data["pm10"]
        for z_data in latest_by_zone.values()
        if isinstance(z_data, dict) and z_data.get("pm10") is not None
    ]

    latest_pm25 = max(pm25_points, key=lambda p: p["hour_utc"]) if pm25_points else None
    latest_pm10 = max(pm10_points, key=lambda p: p["hour_utc"]) if pm10_points else None

    mean_latest_pm25: float | None = None
    if pm25_points:
        mean_latest_pm25 = round(
            sum(float(p["avg_value"]) for p in pm25_points) / len(pm25_points),
            2,
        )

    weather_by_zone = (observations_payload or {}).get("weather_latest_by_zone") or {}
    temp_points = [
        z_w["temperature_2m"]
        for z_w in weather_by_zone.values()
        if isinstance(z_w, dict) and z_w.get("temperature_2m") is not None
    ]
    hum_points = [
        z_w["relative_humidity_2m"]
        for z_w in weather_by_zone.values()
        if isinstance(z_w, dict) and z_w.get("relative_humidity_2m") is not None
    ]
    wind_points = [
        z_w["wind_speed_10m"]
        for z_w in weather_by_zone.values()
        if isinstance(z_w, dict) and z_w.get("wind_speed_10m") is not None
    ]

    return {
        "source_type": validated_st,
        "latest_pm2_5": latest_pm25,
        "bengaluru_zone_mean_pm2_5": mean_latest_pm25,
        "latest_pm10": latest_pm10,
        "latest_temperature": max(temp_points, key=lambda p: p["hour_utc"]) if temp_points else None,
        "latest_humidity": max(hum_points, key=lambda p: p["hour_utc"]) if hum_points else None,
        "latest_wind_speed": max(wind_points, key=lambda p: p["hour_utc"]) if wind_points else None,
        "covered_zones_count": covered_zones,
        "total_zones": total_zones,
        "latest_observation_utc": src_obs.get("latest_observation_utc") or cov_src.get("latest_utc"),
    }


def build_zone_map_frame(
    *,
    zones_payload: dict[str, Any] | None,
    observations_payload: dict[str, Any] | None,
    coverage_payload: dict[str, Any] | None,
    source_type: str,
) -> pd.DataFrame:
    """Combine configured zone centroids with isolated source coverage & latest PM2.5."""
    validated_st = validate_source_type(source_type)
    zones = (zones_payload or {}).get("zones") or []
    if not zones:
        return pd.DataFrame()

    cov_by_zone = (((coverage_payload or {}).get("sources") or {}).get(validated_st) or {}).get("by_zone") or {}
    latest_by_zone = (
        ((observations_payload or {}).get("sources") or {}).get(validated_st) or {}
    ).get("latest_by_zone") or {}

    rows: list[dict[str, Any]] = []
    for z in zones:
        zid = z["zone_id"]
        cov = cov_by_zone.get(zid) or {}
        latest = (latest_by_zone.get(zid) or {}).get("pm2_5")
        pm25_val = float(latest["avg_value"]) if latest and latest.get("avg_value") is not None else None
        rows.append(
            {
                "zone_id": zid,
                "zone_name": z["name"],
                "latitude": float(z["latitude"]),
                "longitude": float(z["longitude"]),
                "latest_pm2_5": pm25_val,
                "unit": latest.get("unit") if latest else "ug/m3",
                "latest_hour_utc": latest.get("hour_utc") if latest else cov.get("latest_pm25_utc"),
                "distinct_hours": int(cov.get("distinct_pm25_hours", 0)),
                "hourly_rows": int(cov.get("hourly_pm25_rows", 0)),
                "source_type": validated_st,
                "aq_source": latest.get("source") if latest else None,
                "has_data": pm25_val is not None or int(cov.get("distinct_pm25_hours", 0)) > 0,
            }
        )
    return pd.DataFrame(rows)


def build_hourly_pm25_trend(
    *,
    observations_payload: dict[str, Any] | None,
    source_type: str,
    zone_id: str | None = None,
) -> pd.DataFrame:
    """Extract chronological hourly PM2.5 series for one source_type (and optional zone)."""
    validated_st = validate_source_type(source_type)
    series = (
        ((observations_payload or {}).get("sources") or {}).get(validated_st) or {}
    ).get("hourly_series") or []
    df = records_to_parameter_frame(
        series,
        parameter="pm2_5",
        expected_source_type=validated_st,
    )
    if df.empty:
        return df
    if zone_id is not None:
        return df[df["zone_id"] == zone_id].reset_index(drop=True)
    agg = (
        df.groupby("hour_utc", as_index=False)
        .agg(
            avg_value=("avg_value", "mean"),
            zone_count=("zone_id", "nunique"),
        )
        .sort_values("hour_utc")
        .reset_index(drop=True)
    )
    agg["avg_value"] = agg["avg_value"].round(2)
    return agg


def build_zone_heatmap_matrix(
    *,
    observations_payload: dict[str, Any] | None,
    source_type: str,
    max_hours: int = 16,
) -> pd.DataFrame:
    """Create a zone x hour PM2.5 concentration matrix without fabricating missing cells."""
    validated_st = validate_source_type(source_type)
    series = (
        ((observations_payload or {}).get("sources") or {}).get(validated_st) or {}
    ).get("hourly_series") or []
    df = records_to_parameter_frame(
        series,
        parameter="pm2_5",
        expected_source_type=validated_st,
    )
    if df.empty:
        return pd.DataFrame()
    recent_hours = sorted(df["hour_utc"].unique())[-max_hours:]
    trimmed = df[df["hour_utc"].isin(recent_hours)].copy()
    trimmed["hour_label"] = trimmed["hour_utc"].dt.tz_convert("Asia/Kolkata").dt.strftime("%d %b %H:%M")
    pivot = trimmed.pivot_table(
        index="zone_name",
        columns="hour_label",
        values="avg_value",
        aggfunc="mean",
    )
    # Reorder columns chronologically
    ordered_labels = [
        pd.Timestamp(h).tz_convert("Asia/Kolkata").strftime("%d %b %H:%M")
        for h in recent_hours
    ]
    ordered_cols = [c for c in ordered_labels if c in pivot.columns]
    return pivot[ordered_cols]
