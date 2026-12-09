"""OpenAQ API v3 client for AirPulse.

Uses OpenAQ API v3 endpoints with X-API-Key authentication, bounded pagination,
and structured error handling.

Data integrity note:
The OpenAQ `/locations/{id}/latest` endpoint returns the most recent available
values per sensor, but measurements can arrive out of order. Future incremental
ingestion pipelines must query `/sensors/{sensor_id}/measurements` over
overlapping time windows with timestamp-based deduplication rather than relying
solely on `/latest`.
"""

from contextlib import AbstractContextManager
from datetime import datetime, timezone
import logging
from typing import Any

import httpx

from backend.app.config import Settings, get_settings
from backend.app.config.zones import Zone
from backend.app.ingestion.http_client import (
    managed_http_session,
    parse_timestamp,
    perform_get_json,
    utc_now,
)
from backend.app.ingestion.schemas import (
    APIErrorInfo,
    DataClassification,
    FetchStatus,
    NormalizedFetchResult,
    NormalizedRecord,
    OpenAQLocationInfo,
    OpenAQLocationsResult,
    OpenAQSensorInfo,
    OpenAQSensorsResult,
)

logger = logging.getLogger(__name__)


def _format_utc_iso(dt: datetime | str) -> str:
    """Format a datetime or ISO string as an OpenAQ-compatible UTC ISO-8601 string."""
    if isinstance(dt, str):
        return dt
    aware = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    return aware.strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_sensor(raw: dict[str, Any]) -> OpenAQSensorInfo:
    """Convert a raw OpenAQ v3 sensor payload into OpenAQSensorInfo."""
    param = raw.get("parameter") or {}
    dt_first = raw.get("datetimeFirst")
    dt_last = raw.get("datetimeLast")
    first_str = dt_first.get("utc") if isinstance(dt_first, dict) else dt_first
    last_str = dt_last.get("utc") if isinstance(dt_last, dict) else dt_last

    return OpenAQSensorInfo(
        sensor_id=int(raw["id"]),
        name=str(raw.get("name") or param.get("name") or f"sensor_{raw['id']}"),
        parameter_id=param.get("id"),
        parameter_name=str(param.get("name") or "unknown"),
        parameter_units=param.get("units"),
        parameter_display_name=param.get("displayName"),
        datetime_first=parse_timestamp(first_str),
        datetime_last=parse_timestamp(last_str),
        metadata={"coverage": raw.get("coverage")} if raw.get("coverage") is not None else {},
    )


def _parse_location(raw: dict[str, Any]) -> OpenAQLocationInfo:
    """Convert a raw OpenAQ v3 location payload into OpenAQLocationInfo."""
    coords = raw.get("coordinates") or {}
    country = raw.get("country") or {}
    provider = raw.get("provider") or {}
    owner = raw.get("owner") or {}
    raw_sensors = raw.get("sensors") or []

    return OpenAQLocationInfo(
        location_id=int(raw["id"]),
        name=str(raw.get("name") or f"location_{raw['id']}"),
        locality=raw.get("locality"),
        timezone=raw.get("timezone"),
        country_code=country.get("code"),
        country_name=country.get("name"),
        provider_name=provider.get("name"),
        owner_name=owner.get("name"),
        is_mobile=raw.get("isMobile"),
        is_monitor=raw.get("isMonitor"),
        latitude=coords.get("latitude"),
        longitude=coords.get("longitude"),
        sensors=[_parse_sensor(item) for item in raw_sensors if isinstance(item, dict) and "id" in item],
        metadata={
            "instruments": raw.get("instruments", []),
            "licenses": raw.get("licenses", []),
        },
    )


def _has_more_pages(meta: dict[str, Any], page: int, limit: int, result_count: int) -> bool:
    """Determine safely whether another OpenAQ page should be requested."""
    if result_count == 0 or result_count < limit:
        return False
    found = meta.get("found")
    if isinstance(found, int):
        return page * limit < found
    return True


class OpenAQClient:
    """Reusable HTTP client for OpenAQ API v3."""

    SOURCE_NAME = "openaq"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        connect_timeout: float | None = None,
        read_timeout: float | None = None,
        http_client: httpx.Client | None = None,
        settings: Settings | None = None,
    ) -> None:
        resolved_settings = settings or get_settings()
        cleaned_key = api_key.strip() if isinstance(api_key, str) else None
        self._api_key = cleaned_key if cleaned_key else resolved_settings.openaq_api_key
        self._base_url = (base_url or resolved_settings.openaq_base_url).rstrip("/")
        self._connect_timeout = (
            connect_timeout if connect_timeout is not None else resolved_settings.http_connect_timeout
        )
        self._read_timeout = (
            read_timeout if read_timeout is not None else resolved_settings.http_read_timeout
        )
        self._http_client = http_client

    def session(self) -> AbstractContextManager[httpx.Client]:
        """Borrow or open a pooled httpx.Client session for multi-request batches."""
        return managed_http_session(
            self,
            connect_timeout=self._connect_timeout,
            read_timeout=self._read_timeout,
        )

    def close(self) -> None:
        """Close an explicitly managed httpx.Client if open."""
        if self._http_client is not None:
            self._http_client.close()
            self._http_client = None

    @property
    def is_configured(self) -> bool:
        """Return True when an OpenAQ API key is available."""
        return bool(self._api_key)

    def _missing_key_error(self) -> APIErrorInfo:
        logger.warning("OpenAQ API request skipped because OPENAQ_API_KEY is not configured.")
        return APIErrorInfo(
            error_type="missing_api_key",
            message="OPENAQ_API_KEY is not configured. Set it in your environment or .env file.",
        )

    def _headers(self) -> dict[str, str]:
        return {
            "X-API-Key": self._api_key or "",
            "Accept": "application/json",
        }

    def _get_paginated(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        limit: int = 100,
        max_pages: int = 5,
    ) -> tuple[list[dict[str, Any]], dict[str, Any], APIErrorInfo | None]:
        """Fetch bounded paginated results from an OpenAQ v3 endpoint."""
        bounded_limit = max(1, min(limit, 1000))
        bounded_max_pages = max(1, max_pages)
        collected: list[dict[str, Any]] = []
        last_meta: dict[str, Any] = {}

        for page in range(1, bounded_max_pages + 1):
            query = dict(params or {})
            query["limit"] = bounded_limit
            query["page"] = page

            payload, error = perform_get_json(
                f"{self._base_url}{path}",
                params=query,
                headers=self._headers(),
                connect_timeout=self._connect_timeout,
                read_timeout=self._read_timeout,
                client=self._http_client,
            )
            if error is not None or payload is None:
                return [], last_meta, error

            raw_results = payload.get("results")
            if not isinstance(raw_results, list):
                return [], last_meta, APIErrorInfo(
                    error_type="invalid_json",
                    message=f"OpenAQ response from {path} did not include a results list.",
                )

            meta = payload.get("meta")
            last_meta = meta if isinstance(meta, dict) else {}
            collected.extend(item for item in raw_results if isinstance(item, dict))

            if not _has_more_pages(last_meta, page, bounded_limit, len(raw_results)):
                break

        return collected, last_meta, None

    def find_locations(
        self,
        bbox: tuple[float, float, float, float],
        *,
        limit: int = 100,
        max_pages: int = 5,
    ) -> OpenAQLocationsResult:
        """Find OpenAQ monitoring locations within a (min_lon, min_lat, max_lon, max_lat) bbox."""
        retrieved_at = utc_now()
        if not self.is_configured:
            return OpenAQLocationsResult(
                status=FetchStatus.MISSING_API_KEY,
                retrieved_at=retrieved_at,
                error=self._missing_key_error(),
            )

        min_lon, min_lat, max_lon, max_lat = bbox
        bbox_param = f"{min_lon:.4f},{min_lat:.4f},{max_lon:.4f},{max_lat:.4f}"
        raw_items, meta, error = self._get_paginated(
            "/locations",
            params={"bbox": bbox_param},
            limit=limit,
            max_pages=max_pages,
        )
        if error is not None:
            return OpenAQLocationsResult(
                status=FetchStatus.API_FAILURE,
                retrieved_at=retrieved_at,
                error=error,
                metadata={"bbox": bbox_param},
            )

        locations = [_parse_location(item) for item in raw_items if "id" in item]
        status = FetchStatus.SUCCESS if locations else FetchStatus.EMPTY
        return OpenAQLocationsResult(
            status=status,
            retrieved_at=retrieved_at,
            locations=locations,
            metadata={"bbox": bbox_param, "meta": meta},
        )

    def get_location_details(self, location_id: int) -> OpenAQLocationsResult:
        """Retrieve detailed metadata for a single OpenAQ v3 location."""
        retrieved_at = utc_now()
        if not self.is_configured:
            return OpenAQLocationsResult(
                status=FetchStatus.MISSING_API_KEY,
                retrieved_at=retrieved_at,
                error=self._missing_key_error(),
            )

        payload, error = perform_get_json(
            f"{self._base_url}/locations/{location_id}",
            headers=self._headers(),
            connect_timeout=self._connect_timeout,
            read_timeout=self._read_timeout,
            client=self._http_client,
        )
        if error is not None or payload is None:
            return OpenAQLocationsResult(
                status=FetchStatus.API_FAILURE,
                retrieved_at=retrieved_at,
                error=error,
                metadata={"location_id": location_id},
            )

        raw_results = payload.get("results")
        if not isinstance(raw_results, list):
            return OpenAQLocationsResult(
                status=FetchStatus.API_FAILURE,
                retrieved_at=retrieved_at,
                error=APIErrorInfo(
                    error_type="invalid_json",
                    message="OpenAQ location details response missing results list.",
                ),
            )

        locations = [_parse_location(item) for item in raw_results if isinstance(item, dict) and "id" in item]
        status = FetchStatus.SUCCESS if locations else FetchStatus.EMPTY
        return OpenAQLocationsResult(
            status=status,
            retrieved_at=retrieved_at,
            locations=locations,
            metadata={"meta": payload.get("meta", {})},
        )

    def get_location_sensors(
        self,
        location_id: int,
        *,
        limit: int = 100,
        max_pages: int = 5,
    ) -> OpenAQSensorsResult:
        """Retrieve sensors belonging to an OpenAQ v3 location."""
        retrieved_at = utc_now()
        if not self.is_configured:
            return OpenAQSensorsResult(
                status=FetchStatus.MISSING_API_KEY,
                retrieved_at=retrieved_at,
                location_id=location_id,
                error=self._missing_key_error(),
            )

        raw_items, meta, error = self._get_paginated(
            f"/locations/{location_id}/sensors",
            limit=limit,
            max_pages=max_pages,
        )
        if error is not None:
            return OpenAQSensorsResult(
                status=FetchStatus.API_FAILURE,
                retrieved_at=retrieved_at,
                location_id=location_id,
                error=error,
            )

        sensors = [_parse_sensor(item) for item in raw_items if "id" in item]
        status = FetchStatus.SUCCESS if sensors else FetchStatus.EMPTY
        return OpenAQSensorsResult(
            status=status,
            retrieved_at=retrieved_at,
            location_id=location_id,
            sensors=sensors,
            metadata={"meta": meta},
        )

    def get_latest_measurements(
        self,
        location_id: int,
        *,
        zone: Zone | None = None,
        sensor_parameter_map: dict[int, tuple[str, str | None]] | None = None,
        limit: int = 100,
        max_pages: int = 5,
    ) -> NormalizedFetchResult:
        """Retrieve latest measurements for an OpenAQ location.

        Note: `/locations/{id}/latest` is a snapshot of most recent values and must
        not be treated as a complete incremental feed because records can arrive
        out of order.
        """
        retrieved_at = utc_now()
        if not self.is_configured:
            return NormalizedFetchResult(
                source=self.SOURCE_NAME,
                status=FetchStatus.MISSING_API_KEY,
                data_classification=DataClassification.API_FAILURE,
                retrieved_at=retrieved_at,
                zone_id=zone.zone_id if zone else None,
                zone_name=zone.name if zone else None,
                error=self._missing_key_error(),
            )

        raw_items, meta, error = self._get_paginated(
            f"/locations/{location_id}/latest",
            limit=limit,
            max_pages=max_pages,
        )
        if error is not None:
            return NormalizedFetchResult(
                source=self.SOURCE_NAME,
                status=FetchStatus.API_FAILURE,
                data_classification=DataClassification.API_FAILURE,
                retrieved_at=retrieved_at,
                zone_id=zone.zone_id if zone else None,
                zone_name=zone.name if zone else None,
                error=error,
                metadata={"location_id": location_id},
            )

        records: list[NormalizedRecord] = []
        param_lookup = sensor_parameter_map or {}
        for item in raw_items:
            sensor_id = item.get("sensorsId")
            raw_value = item.get("value")
            value = float(raw_value) if isinstance(raw_value, (int, float)) else None
            dt_obj = item.get("datetime") or {}
            ts_str = dt_obj.get("utc") if isinstance(dt_obj, dict) else None
            coords = item.get("coordinates") or {}

            param_name, param_unit = param_lookup.get(
                int(sensor_id) if sensor_id is not None else -1,
                (f"sensor_{sensor_id}" if sensor_id is not None else "unknown", None),
            )
            classification = (
                DataClassification.GROUND_OBSERVATION
                if value is not None
                else DataClassification.MISSING_DATA
            )
            records.append(
                NormalizedRecord(
                    source=self.SOURCE_NAME,
                    zone_id=zone.zone_id if zone else None,
                    zone_name=zone.name if zone else None,
                    latitude=coords.get("latitude"),
                    longitude=coords.get("longitude"),
                    parameter=param_name,
                    value=value,
                    unit=param_unit,
                    timestamp=parse_timestamp(ts_str),
                    retrieved_at=retrieved_at,
                    station_id=item.get("locationsId", location_id),
                    sensor_id=sensor_id,
                    data_type=classification,
                    metadata={"endpoint": "latest", "datetime_raw": dt_obj},
                )
            )

        status = FetchStatus.SUCCESS if records else FetchStatus.EMPTY
        return NormalizedFetchResult(
            source=self.SOURCE_NAME,
            status=status,
            data_classification=DataClassification.GROUND_OBSERVATION,
            retrieved_at=retrieved_at,
            zone_id=zone.zone_id if zone else None,
            zone_name=zone.name if zone else None,
            records=records,
            metadata={"location_id": location_id, "meta": meta},
            raw_response={"meta": meta, "results": raw_items},
        )

    def get_sensor_measurements(
        self,
        sensor_id: int,
        datetime_from: datetime | str,
        datetime_to: datetime | str,
        *,
        zone: Zone | None = None,
        station_id: int | None = None,
        limit: int = 100,
        max_pages: int = 10,
    ) -> NormalizedFetchResult:
        """Retrieve individual sensor measurements over a specified time window."""
        retrieved_at = utc_now()
        if not self.is_configured:
            return NormalizedFetchResult(
                source=self.SOURCE_NAME,
                status=FetchStatus.MISSING_API_KEY,
                data_classification=DataClassification.API_FAILURE,
                retrieved_at=retrieved_at,
                zone_id=zone.zone_id if zone else None,
                zone_name=zone.name if zone else None,
                error=self._missing_key_error(),
            )

        from_iso = _format_utc_iso(datetime_from)
        to_iso = _format_utc_iso(datetime_to)
        raw_items, meta, error = self._get_paginated(
            f"/sensors/{sensor_id}/measurements",
            params={"datetime_from": from_iso, "datetime_to": to_iso},
            limit=limit,
            max_pages=max_pages,
        )
        if error is not None:
            return NormalizedFetchResult(
                source=self.SOURCE_NAME,
                status=FetchStatus.API_FAILURE,
                data_classification=DataClassification.API_FAILURE,
                retrieved_at=retrieved_at,
                zone_id=zone.zone_id if zone else None,
                zone_name=zone.name if zone else None,
                error=error,
                metadata={
                    "sensor_id": sensor_id,
                    "datetime_from": from_iso,
                    "datetime_to": to_iso,
                },
            )

        records: list[NormalizedRecord] = []
        for item in raw_items:
            raw_value = item.get("value")
            value = float(raw_value) if isinstance(raw_value, (int, float)) else None
            param = item.get("parameter") or {}
            period = item.get("period") or {}
            coords = item.get("coordinates") or {}

            dt_to = period.get("datetimeTo") or {}
            dt_from = period.get("datetimeFrom") or {}
            ts_str = (
                (dt_to.get("utc") if isinstance(dt_to, dict) else dt_to)
                or (dt_from.get("utc") if isinstance(dt_from, dict) else dt_from)
            )
            classification = (
                DataClassification.GROUND_OBSERVATION
                if value is not None
                else DataClassification.MISSING_DATA
            )
            records.append(
                NormalizedRecord(
                    source=self.SOURCE_NAME,
                    zone_id=zone.zone_id if zone else None,
                    zone_name=zone.name if zone else None,
                    latitude=coords.get("latitude") if isinstance(coords, dict) else None,
                    longitude=coords.get("longitude") if isinstance(coords, dict) else None,
                    parameter=str(param.get("name") or "unknown"),
                    value=value,
                    unit=param.get("units"),
                    timestamp=parse_timestamp(ts_str),
                    retrieved_at=retrieved_at,
                    station_id=station_id,
                    sensor_id=sensor_id,
                    data_type=classification,
                    metadata={
                        "endpoint": "sensor_measurements",
                        "period": period,
                        "flag_info": item.get("flagInfo"),
                        "coverage": item.get("coverage"),
                    },
                )
            )

        status = FetchStatus.SUCCESS if records else FetchStatus.EMPTY
        return NormalizedFetchResult(
            source=self.SOURCE_NAME,
            status=status,
            data_classification=DataClassification.GROUND_OBSERVATION,
            retrieved_at=retrieved_at,
            zone_id=zone.zone_id if zone else None,
            zone_name=zone.name if zone else None,
            records=records,
            metadata={
                "sensor_id": sensor_id,
                "datetime_from": from_iso,
                "datetime_to": to_iso,
                "meta": meta,
            },
            raw_response={"meta": meta, "results": raw_items},
        )
