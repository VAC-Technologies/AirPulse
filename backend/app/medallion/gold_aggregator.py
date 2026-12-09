"""Gold layer aggregator: Silver measurements -> hourly AQ, weather & zone summaries."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
import logging
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.database.models import SilverMeasurement
from backend.app.database.repositories import (
    upsert_gold_hourly_air_quality,
    upsert_gold_hourly_weather,
    upsert_gold_zone_summaries,
)
from backend.app.medallion.validation import (
    AIR_QUALITY_PARAMETERS,
    WEATHER_PARAMETERS,
)

logger = logging.getLogger(__name__)


@dataclass
class GoldAggregationSummary:
    """Structured execution counts for Silver -> Gold aggregation."""

    silver_rows_scanned: int = 0
    aq_rows_upserted: int = 0
    weather_rows_upserted: int = 0
    zone_summary_rows_upserted: int = 0


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _truncate_hour_utc(dt: datetime) -> datetime:
    utc_dt = _ensure_utc(dt)
    return utc_dt.replace(minute=0, second=0, microsecond=0)


def _is_weather_row(row: SilverMeasurement) -> bool:
    if row.parameter in WEATHER_PARAMETERS:
        return True
    if row.parameter in AIR_QUALITY_PARAMETERS:
        return False
    return row.source == "openmeteo_weather"


_HOURLY_GRID_EXPECTED_COUNT: dict[str, int] = {
    "openmeteo_weather": 1,
    "openmeteo_air_quality": 1,
}


def _compute_group_metrics(
    rows: Sequence[SilverMeasurement],
    *,
    expected_count: int | None,
) -> dict[str, Any]:
    """Compute aggregate statistics while keeping missing values and unknown cadence explicit."""
    valid_values = [
        float(row.value)
        for row in rows
        if not row.is_missing and row.value is not None
    ]
    measurement_count = len(valid_values)
    missing_count = sum(1 for row in rows if row.is_missing or row.value is None)

    if measurement_count > 0:
        avg_val: float | None = round(sum(valid_values) / measurement_count, 6)
        min_val: float | None = min(valid_values)
        max_val: float | None = max(valid_values)
        if expected_count is None:
            quality_flag = "observed_cadence_unknown"
        elif measurement_count >= expected_count and missing_count == 0:
            quality_flag = "complete"
        else:
            quality_flag = "partial"
    else:
        avg_val = None
        min_val = None
        max_val = None
        quality_flag = "missing_only"

    if expected_count is not None and expected_count > 0:
        completeness: float | None = round(min(1.0, measurement_count / expected_count), 4)
    else:
        completeness = None

    return {
        "avg_value": avg_val,
        "min_value": min_val,
        "max_value": max_val,
        "measurement_count": measurement_count,
        "missing_count": missing_count,
        "expected_count": expected_count,
        "completeness_ratio": completeness,
        "data_quality_flag": quality_flag,
    }


class GoldAggregator:
    """Builds analytics-ready Gold aggregates strictly separated by source, type, and unit."""

    def aggregate(
        self,
        session: Session,
        *,
        sources: Sequence[str] | None = None,
    ) -> GoldAggregationSummary:
        """Compute and idempotently upsert Gold hourly AQ, weather, and zone summaries."""
        stmt = select(SilverMeasurement)
        if sources:
            stmt = stmt.where(SilverMeasurement.source.in_(list(sources)))

        silver_rows = list(session.scalars(stmt).all())
        summary = GoldAggregationSummary(silver_rows_scanned=len(silver_rows))
        if not silver_rows:
            return summary

        aq_groups: dict[tuple[str, datetime, str, str, str, str], list[SilverMeasurement]] = (
            defaultdict(list)
        )
        weather_groups: dict[tuple[str, datetime, str, str, str, str], list[SilverMeasurement]] = (
            defaultdict(list)
        )
        daily_groups: dict[tuple[str, date, str, str, str, str], list[SilverMeasurement]] = (
            defaultdict(list)
        )

        for row in silver_rows:
            hour_utc = _truncate_hour_utc(row.observed_at_utc)
            unit_key = row.unit or "unknown"
            hourly_key = (
                row.zone_id,
                hour_utc,
                row.parameter,
                unit_key,
                row.source,
                row.source_type,
            )
            if _is_weather_row(row):
                weather_groups[hourly_key].append(row)
            else:
                aq_groups[hourly_key].append(row)

            daily_key = (
                row.zone_id,
                hour_utc.date(),
                row.parameter,
                unit_key,
                row.source,
                row.source_type,
            )
            daily_groups[daily_key].append(row)

        aq_payloads = [
            {
                "zone_id": zone_id,
                "zone_name": group[0].zone_name,
                "hour_utc": hour_utc,
                "parameter": parameter,
                "unit": unit,
                "source": source,
                "source_type": source_type,
                **_compute_group_metrics(
                    group,
                    expected_count=_HOURLY_GRID_EXPECTED_COUNT.get(source),
                ),
            }
            for (zone_id, hour_utc, parameter, unit, source, source_type), group in aq_groups.items()
        ]

        weather_payloads = [
            {
                "zone_id": zone_id,
                "zone_name": group[0].zone_name,
                "hour_utc": hour_utc,
                "parameter": parameter,
                "unit": unit,
                "source": source,
                "source_type": source_type,
                **_compute_group_metrics(
                    group,
                    expected_count=_HOURLY_GRID_EXPECTED_COUNT.get(source),
                ),
            }
            for (
                zone_id,
                hour_utc,
                parameter,
                unit,
                source,
                source_type,
            ), group in weather_groups.items()
        ]

        zone_summary_payloads = []
        for (
            zone_id,
            summary_date,
            parameter,
            unit,
            source,
            source_type,
        ), group in daily_groups.items():
            # Daily expected count depends on partial-day fetch windows and station cadence;
            # leave completeness unknown unless an expected daily cadence is established.
            metrics = _compute_group_metrics(group, expected_count=None)
            hours_with_data = len(
                {
                    _truncate_hour_utc(row.observed_at_utc)
                    for row in group
                    if not row.is_missing and row.value is not None
                }
            )
            zone_summary_payloads.append(
                {
                    "zone_id": zone_id,
                    "zone_name": group[0].zone_name,
                    "summary_date_utc": summary_date,
                    "parameter": parameter,
                    "unit": unit,
                    "source": source,
                    "source_type": source_type,
                    "avg_value": metrics["avg_value"],
                    "min_value": metrics["min_value"],
                    "max_value": metrics["max_value"],
                    "measurement_count": metrics["measurement_count"],
                    "missing_count": metrics["missing_count"],
                    "hours_with_data": hours_with_data,
                    "completeness_ratio": metrics["completeness_ratio"],
                    "data_quality_flag": metrics["data_quality_flag"],
                }
            )

        summary.aq_rows_upserted = upsert_gold_hourly_air_quality(session, aq_payloads)
        summary.weather_rows_upserted = upsert_gold_hourly_weather(session, weather_payloads)
        summary.zone_summary_rows_upserted = upsert_gold_zone_summaries(
            session,
            zone_summary_payloads,
        )

        logger.info(
            "Gold aggregation complete: silver_scanned=%d, aq_hourly=%d, weather_hourly=%d, zone_summaries=%d.",
            summary.silver_rows_scanned,
            summary.aq_rows_upserted,
            summary.weather_rows_upserted,
            summary.zone_summary_rows_upserted,
        )
        return summary
