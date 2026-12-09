"""Shared normalization helpers for Open-Meteo hourly JSON APIs."""

from collections.abc import Callable, Sequence
import logging
from typing import Any

import httpx

from backend.app.config.zones import Zone, get_all_zones
from backend.app.ingestion.http_client import parse_timestamp, perform_get_json, utc_now
from backend.app.ingestion.schemas import (
    APIErrorInfo,
    DataClassification,
    FetchStatus,
    NormalizedFetchResult,
    NormalizedRecord,
)

logger = logging.getLogger(__name__)


def fetch_openmeteo_hourly_for_zone(
    *,
    source_name: str,
    endpoint_url: str,
    zone: Zone,
    variables: Sequence[str],
    forecast_days: int = 1,
    connect_timeout: float = 5.0,
    read_timeout: float = 15.0,
    http_client: httpx.Client | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> NormalizedFetchResult:
    """Query an Open-Meteo hourly endpoint for a zone and normalize records."""
    retrieved_at = utc_now()
    params = {
        "latitude": zone.latitude,
        "longitude": zone.longitude,
        "hourly": ",".join(variables),
        "timezone": zone.timezone,
        "forecast_days": forecast_days,
    }

    payload, error = perform_get_json(
        endpoint_url,
        params=params,
        connect_timeout=connect_timeout,
        read_timeout=read_timeout,
        client=http_client,
    )
    if error is not None or payload is None:
        return NormalizedFetchResult(
            source=source_name,
            status=FetchStatus.API_FAILURE,
            data_classification=DataClassification.API_FAILURE,
            retrieved_at=retrieved_at,
            zone_id=zone.zone_id,
            zone_name=zone.name,
            error=error,
            metadata={"endpoint": endpoint_url, **(extra_metadata or {})},
        )

    hourly = payload.get("hourly")
    if not isinstance(hourly, dict) or not isinstance(hourly.get("time"), list):
        return NormalizedFetchResult(
            source=source_name,
            status=FetchStatus.API_FAILURE,
            data_classification=DataClassification.API_FAILURE,
            retrieved_at=retrieved_at,
            zone_id=zone.zone_id,
            zone_name=zone.name,
            error=APIErrorInfo(
                error_type="invalid_json",
                message=f"Open-Meteo response from {endpoint_url} is missing hourly.time.",
            ),
        )

    times = hourly["time"]
    if not times:
        return NormalizedFetchResult(
            source=source_name,
            status=FetchStatus.EMPTY,
            data_classification=DataClassification.MODEL_FORECAST,
            retrieved_at=retrieved_at,
            zone_id=zone.zone_id,
            zone_name=zone.name,
            records=[],
            metadata={"endpoint": endpoint_url, **(extra_metadata or {})},
        )

    hourly_units = payload.get("hourly_units") if isinstance(payload.get("hourly_units"), dict) else {}
    response_tz = payload.get("timezone") if isinstance(payload.get("timezone"), str) else zone.timezone
    response_lat = payload.get("latitude")
    response_lon = payload.get("longitude")

    records: list[NormalizedRecord] = []
    for idx, raw_time in enumerate(times):
        timestamp = parse_timestamp(str(raw_time), default_tz=response_tz)
        for variable in variables:
            series = hourly.get(variable)
            raw_value = series[idx] if isinstance(series, list) and idx < len(series) else None
            value = float(raw_value) if isinstance(raw_value, (int, float)) else None
            classification = (
                DataClassification.MODEL_FORECAST
                if value is not None
                else DataClassification.MISSING_DATA
            )
            records.append(
                NormalizedRecord(
                    source=source_name,
                    zone_id=zone.zone_id,
                    zone_name=zone.name,
                    latitude=float(response_lat) if isinstance(response_lat, (int, float)) else zone.latitude,
                    longitude=float(response_lon) if isinstance(response_lon, (int, float)) else zone.longitude,
                    parameter=variable,
                    value=value,
                    unit=hourly_units.get(variable),
                    timestamp=timestamp,
                    retrieved_at=retrieved_at,
                    data_type=classification,
                    metadata={
                        "is_model_generated": True,
                        "provider_timezone": response_tz,
                        "requested_latitude": zone.latitude,
                        "requested_longitude": zone.longitude,
                        **(extra_metadata or {}),
                    },
                )
            )

    return NormalizedFetchResult(
        source=source_name,
        status=FetchStatus.SUCCESS,
        data_classification=DataClassification.MODEL_FORECAST,
        retrieved_at=retrieved_at,
        zone_id=zone.zone_id,
        zone_name=zone.name,
        records=records,
        metadata={
            "endpoint": endpoint_url,
            "hourly_units": hourly_units,
            "is_model_generated": True,
            **(extra_metadata or {}),
        },
        raw_response=payload,
    )


def fetch_for_zones(
    fetcher: Callable[[Zone], NormalizedFetchResult],
    zones: Sequence[Zone] | None = None,
) -> dict[str, NormalizedFetchResult]:
    """Execute a zone-level fetcher across multiple configured zones."""
    target_zones = tuple(zones) if zones is not None else get_all_zones()
    return {zone.zone_id: fetcher(zone) for zone in target_zones}
