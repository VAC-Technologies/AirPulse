"""Bengaluru geographical zones and Gold data coverage overview endpoints."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, status
from sqlalchemy import func, inspect, select
from sqlalchemy.orm import Session

from backend.app.api.dependencies import get_app_settings, get_db_session
from backend.app.api.errors import COMMON_ERROR_RESPONSES, AirPulseAPIError
from backend.app.api.schemas import (
    DataCoverageResponse,
    SourceCoverageSummary,
    ZoneCoverageItem,
    ZoneInfoSchema,
    ZonesListResponse,
)
from backend.app.config import Settings
from backend.app.config.zones import get_all_zones
from backend.app.database.models import GoldHourlyAirQuality, GoldHourlyWeather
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
