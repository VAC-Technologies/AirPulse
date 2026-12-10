"""Bengaluru geographical zones and Gold data coverage overview endpoints."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, status
from sqlalchemy import func, inspect, select
from sqlalchemy.orm import Session

from backend.app.api.dependencies import (
    get_app_settings,
    get_db_session,
    validate_api_source_type,
    validate_zone_id,
)
from backend.app.api.errors import COMMON_ERROR_RESPONSES, AirPulseAPIError
from backend.app.api.schemas import (
    DataCoverageResponse,
    DataObservationsResponse,
    ObservedMetricPoint,
    SourceCoverageSummary,
    SourceObservationsBlock,
    ZoneCoverageItem,
    ZoneInfoSchema,
    ZoneLatestSnapshot,
    ZonesListResponse,
)
from backend.app.config import Settings
from backend.app.config.zones import get_all_zones
from backend.app.database.models import GoldHourlyAirQuality, GoldHourlyWeather
from backend.app.database.repositories import (
    fetch_gold_hourly_air_quality,
    fetch_gold_hourly_weather,
)
from backend.app.models.data import VALID_SOURCE_TYPES

router = APIRouter(prefix="/api/v1", tags=["Data"], responses=COMMON_ERROR_RESPONSES)


def _to_iso_utc(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc).isoformat()
    return dt.astimezone(timezone.utc).isoformat()


def _latest_collection_health_ts(monitoring_dir: Path) -> str | None:
    if not monitoring_dir.exists():
        return None
    candidates = sorted(
        monitoring_dir.glob("collection_health_*.json"),
        key=lambda p: p.name,
        reverse=True,
    )
    for path in candidates:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            ts = payload.get("generated_at_utc")
            if ts:
                return str(ts)
        except (OSError, json.JSONDecodeError):
            continue
    return None


@router.get(
    "/zones",
    response_model=ZonesListResponse,
    summary="List configured Bengaluru geographical zones",
    description=(
        "Returns the 10 configured Bengaluru target zones with approximate reference coordinates. "
        "Coordinates represent target zone centroids, not confirmed monitoring station positions."
    ),
)
def list_zones() -> ZonesListResponse:
    """Return all configured Bengaluru zones."""
    zones = get_all_zones()
    return ZonesListResponse(
        count=len(zones),
        coordinate_note=(
            "Coordinates represent approximate Bengaluru zone reference centroids, not confirmed "
            "physical monitoring station coordinates."
        ),
        zones=[
            ZoneInfoSchema(
                zone_id=z.zone_id,
                name=z.name,
                latitude=z.latitude,
                longitude=z.longitude,
                city=z.city,
                state=z.state,
                country=z.country,
                timezone=z.timezone,
            )
            for z in zones
        ],
    )


@router.get(
    "/data/coverage",
    response_model=DataCoverageResponse,
    summary="Inspect Gold PM2.5 and weather coverage per zone and source_type",
    description=(
        "Queries Gold hourly air-quality (PM2.5) and weather tables read-only using SQL aggregation, "
        "strictly separating ground_observation from model_forecast without fabricating values."
    ),
)
def get_data_coverage(
    settings: Settings = Depends(get_app_settings),
    session: Session = Depends(get_db_session),
) -> DataCoverageResponse:
    """Return real Gold coverage statistics across all 10 Bengaluru zones."""
    conn = session.connection()
    existing_tables = set(inspect(conn).get_table_names())
    required = {"gold_hourly_air_quality", "gold_hourly_weather"}
    if not required.issubset(existing_tables):
        raise AirPulseAPIError(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            code="database_uninitialized",
            message=(
                f"Required Gold database tables missing: {sorted(required - existing_tables)}. "
                "Run alembic upgrade head first."
            ),
        )

    configured_zones = get_all_zones()

    aq_stmt = (
        select(
            GoldHourlyAirQuality.source_type,
            GoldHourlyAirQuality.zone_id,
            GoldHourlyAirQuality.source,
            func.count(GoldHourlyAirQuality.id),
            func.count(func.distinct(GoldHourlyAirQuality.hour_utc)),
            func.min(GoldHourlyAirQuality.hour_utc),
            func.max(GoldHourlyAirQuality.hour_utc),
        )
        .where(
            GoldHourlyAirQuality.parameter == "pm2_5",
            GoldHourlyAirQuality.avg_value.is_not(None),
        )
        .group_by(
            GoldHourlyAirQuality.source_type,
            GoldHourlyAirQuality.zone_id,
            GoldHourlyAirQuality.source,
        )
    )
    aq_agg_rows = session.execute(aq_stmt).all()

    overall_aq_stmt = (
        select(
            GoldHourlyAirQuality.source_type,
            func.count(GoldHourlyAirQuality.id),
            func.count(func.distinct(GoldHourlyAirQuality.hour_utc)),
            func.min(GoldHourlyAirQuality.hour_utc),
            func.max(GoldHourlyAirQuality.hour_utc),
        )
        .where(
            GoldHourlyAirQuality.parameter == "pm2_5",
            GoldHourlyAirQuality.avg_value.is_not(None),
        )
        .group_by(GoldHourlyAirQuality.source_type)
    )
    overall_by_type = {
        row[0]: {
            "total_rows": int(row[1] or 0),
            "distinct_hours": int(row[2] or 0),
            "earliest": _to_iso_utc(row[3]),
            "latest": _to_iso_utc(row[4]),
        }
        for row in session.execute(overall_aq_stmt).all()
    }

    # Index per-(source_type, zone_id)
    zone_map: dict[tuple[str, str], dict[str, Any]] = {}
    sources_by_type: dict[str, set[str]] = {st: set() for st in VALID_SOURCE_TYPES}
    for st, zid, src, row_cnt, distinct_h, min_dt, max_dt in aq_agg_rows:
        if st in sources_by_type and src:
            sources_by_type[st].add(str(src))
        key = (str(st), str(zid))
        entry = zone_map.setdefault(
            key,
            {"rows": 0, "hours": 0, "earliest": None, "latest": None},
        )
        entry["rows"] += int(row_cnt or 0)
        entry["hours"] = max(entry["hours"], int(distinct_h or 0))
        if min_dt is not None:
            min_iso = _to_iso_utc(min_dt)
            if entry["earliest"] is None or (min_iso and min_iso < entry["earliest"]):
                entry["earliest"] = min_iso
        if max_dt is not None:
            max_iso = _to_iso_utc(max_dt)
            if entry["latest"] is None or (max_iso and max_iso > entry["latest"]):
                entry["latest"] = max_iso

    sources_payload: dict[str, SourceCoverageSummary] = {}
    for st in VALID_SOURCE_TYPES:
        by_zone: dict[str, ZoneCoverageItem] = {}
        uncovered: list[str] = []
        covered_count = 0
        for z in configured_zones:
            stats = zone_map.get((st, z.zone_id))
            rows_cnt = stats["rows"] if stats else 0
            hours_cnt = stats["hours"] if stats else 0
            has_cov = hours_cnt > 0
            if has_cov:
                covered_count += 1
            else:
                uncovered.append(z.zone_id)
            by_zone[z.zone_id] = ZoneCoverageItem(
                zone_id=z.zone_id,
                zone_name=z.name,
                hourly_pm25_rows=rows_cnt,
                distinct_pm25_hours=hours_cnt,
                earliest_pm25_utc=stats["earliest"] if stats else None,
                latest_pm25_utc=stats["latest"] if stats else None,
                has_pm25_coverage=has_cov,
            )

        totals = overall_by_type.get(st, {})
        sources_payload[st] = SourceCoverageSummary(
            source_type=st,  # type: ignore[arg-type]
            sources_present=sorted(sources_by_type.get(st, set())),
            total_pm25_rows=int(totals.get("total_rows", 0)),
            distinct_hours=int(totals.get("distinct_hours", 0)),
            earliest_utc=totals.get("earliest"),
            latest_utc=totals.get("latest"),
            covered_zones_count=covered_count,
            uncovered_zones=uncovered,
            by_zone=by_zone,
        )

    # Lightweight Gold weather summary
    weather_stmt = (
        select(
            GoldHourlyWeather.source,
            GoldHourlyWeather.source_type,
            func.count(GoldHourlyWeather.id),
            func.count(func.distinct(GoldHourlyWeather.zone_id)),
            func.count(func.distinct(GoldHourlyWeather.hour_utc)),
            func.min(GoldHourlyWeather.hour_utc),
            func.max(GoldHourlyWeather.hour_utc),
        )
        .group_by(GoldHourlyWeather.source, GoldHourlyWeather.source_type)
    )
    weather_sources = [
        {
            "source": str(src),
            "source_type": str(st),
            "total_rows": int(cnt or 0),
            "zones_covered": int(z_cnt or 0),
            "distinct_hours": int(h_cnt or 0),
            "earliest_utc": _to_iso_utc(min_dt),
            "latest_utc": _to_iso_utc(max_dt),
        }
        for src, st, cnt, z_cnt, h_cnt, min_dt, max_dt in session.execute(weather_stmt).all()
    ]

    return DataCoverageResponse(
        evaluated_at_utc=datetime.now(timezone.utc).isoformat(),
        total_configured_zones=len(configured_zones),
        sources=sources_payload,
        weather_coverage={"sources": weather_sources},
        latest_collection_health_report_utc=_latest_collection_health_ts(
            Path(settings.monitoring_output_dir)
        ),
    )


@router.get(
    "/data/observations",
    response_model=DataObservationsResponse,
    summary="Read latest and recent hourly Gold air-quality and weather observations",
    description=(
        "Returns recent Gold hourly PM2.5/PM10 observations strictly isolated by source_type "
        "(ground_observation vs model_forecast) alongside meteorological measurements with units "
        "and observation timestamps preserved."
    ),
)
def get_data_observations(
    zone_id: str | None = None,
    source_type: str | None = None,
    limit_hours: int = 48,
    session: Session = Depends(get_db_session),
) -> DataObservationsResponse:
    """Return source-separated Gold observations and latest snapshots."""
    if limit_hours < 1 or limit_hours > 336:
        raise AirPulseAPIError(
            status_code=status.HTTP_400_BAD_REQUEST,
            code="invalid_limit_hours",
            message="limit_hours must be between 1 and 336.",
        )

    validated_zone = validate_zone_id(zone_id) if zone_id is not None else None
    target_sources = (
        (validate_api_source_type(source_type),) if source_type is not None else VALID_SOURCE_TYPES
    )

    conn = session.connection()
    existing_tables = set(inspect(conn).get_table_names())
    required = {"gold_hourly_air_quality", "gold_hourly_weather"}
    if not required.issubset(existing_tables):
        raise AirPulseAPIError(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            code="database_uninitialized",
            message=(
                f"Required Gold database tables missing: {sorted(required - existing_tables)}. "
                "Run alembic upgrade head first."
            ),
        )

    zones_filter = [validated_zone] if validated_zone else None
    configured_zones = (
        [z for z in get_all_zones() if z.zone_id == validated_zone]
        if validated_zone
        else list(get_all_zones())
    )

    aq_rows = fetch_gold_hourly_air_quality(
        session,
        source_types=list(target_sources),
        zones=zones_filter,
        parameters=["pm2_5", "pm10"],
    )
    weather_rows = fetch_gold_hourly_weather(
        session,
        zones=zones_filter,
        parameters=[
            "temperature_2m",
            "relative_humidity_2m",
            "wind_speed_10m",
            "wind_direction_10m",
            "surface_pressure",
            "precipitation",
        ],
    )

    sources_blocks: dict[str, SourceObservationsBlock] = {}
    for st in target_sources:
        st_rows = [r for r in aq_rows if r.source_type == st and r.avg_value is not None]
        distinct_hours = sorted({r.hour_utc for r in st_rows})
        allowed_hours = set(distinct_hours[-limit_hours:])
        scoped_rows = [r for r in st_rows if r.hour_utc in allowed_hours]

        latest_map: dict[tuple[str, str], GoldHourlyAirQuality] = {}
        latest_obs_iso: str | None = None
        points: list[ObservedMetricPoint] = []
        for row in scoped_rows:
            iso_hr = _to_iso_utc(row.hour_utc) or ""
            if latest_obs_iso is None or iso_hr > latest_obs_iso:
                latest_obs_iso = iso_hr
            pt = ObservedMetricPoint(
                zone_id=row.zone_id,
                zone_name=row.zone_name,
                hour_utc=iso_hr,
                parameter=row.parameter,
                avg_value=round(float(row.avg_value), 4),
                unit=row.unit,
                source=row.source,
                source_type=row.source_type,  # type: ignore[arg-type]
            )
            points.append(pt)
            key = (row.zone_id, row.parameter)
            prev = latest_map.get(key)
            if prev is None or row.hour_utc >= prev.hour_utc:
                latest_map[key] = row

        by_zone_latest: dict[str, ZoneLatestSnapshot] = {}
        for z in configured_zones:
            pm25_row = latest_map.get((z.zone_id, "pm2_5"))
            pm10_row = latest_map.get((z.zone_id, "pm10"))
            by_zone_latest[z.zone_id] = ZoneLatestSnapshot(
                zone_id=z.zone_id,
                zone_name=z.name,
                pm2_5=(
                    ObservedMetricPoint(
                        zone_id=pm25_row.zone_id,
                        zone_name=pm25_row.zone_name,
                        hour_utc=_to_iso_utc(pm25_row.hour_utc) or "",
                        parameter=pm25_row.parameter,
                        avg_value=round(float(pm25_row.avg_value), 4),
                        unit=pm25_row.unit,
                        source=pm25_row.source,
                        source_type=pm25_row.source_type,  # type: ignore[arg-type]
                    )
                    if pm25_row is not None and pm25_row.avg_value is not None
                    else None
                ),
                pm10=(
                    ObservedMetricPoint(
                        zone_id=pm10_row.zone_id,
                        zone_name=pm10_row.zone_name,
                        hour_utc=_to_iso_utc(pm10_row.hour_utc) or "",
                        parameter=pm10_row.parameter,
                        avg_value=round(float(pm10_row.avg_value), 4),
                        unit=pm10_row.unit,
                        source=pm10_row.source,
                        source_type=pm10_row.source_type,  # type: ignore[arg-type]
                    )
                    if pm10_row is not None and pm10_row.avg_value is not None
                    else None
                ),
            )

        sources_blocks[st] = SourceObservationsBlock(
            source_type=st,  # type: ignore[arg-type]
            latest_observation_utc=latest_obs_iso,
            latest_by_zone=by_zone_latest,
            hourly_series=points,
        )

    valid_weather = [r for r in weather_rows if r.avg_value is not None]
    w_hours = sorted({r.hour_utc for r in valid_weather})
    w_allowed = set(w_hours[-limit_hours:])
    w_points: list[ObservedMetricPoint] = []
    w_latest: dict[str, dict[str, ObservedMetricPoint]] = {}
    for row in valid_weather:
        if row.hour_utc not in w_allowed:
            continue
        pt = ObservedMetricPoint(
            zone_id=row.zone_id,
            zone_name=row.zone_name,
            hour_utc=_to_iso_utc(row.hour_utc) or "",
            parameter=row.parameter,
            avg_value=round(float(row.avg_value), 4),
            unit=row.unit,
            source=row.source,
            source_type=row.source_type,  # type: ignore[arg-type]
        )
        w_points.append(pt)
        z_bucket = w_latest.setdefault(row.zone_id, {})
        prev_pt = z_bucket.get(row.parameter)
        if prev_pt is None or pt.hour_utc >= prev_pt.hour_utc:
            z_bucket[row.parameter] = pt

    return DataObservationsResponse(
        retrieved_at_utc=datetime.now(timezone.utc).isoformat(),
        zone_filter=validated_zone,
        limit_hours=limit_hours,
        sources=sources_blocks,
        weather_latest_by_zone=w_latest,
        weather_hourly_series=w_points,
    )
