"""Silver layer processor: Bronze JSON envelopes -> validated Silver DB tables."""

from dataclasses import dataclass, field
import json
import logging
from typing import Any

from sqlalchemy.orm import Session

from backend.app.database.repositories import (
    insert_rejected_records,
    upsert_silver_measurements,
)
from backend.app.medallion.bronze_reader import BronzeEnvelope, BronzeFileError, BronzeReadResult
from backend.app.medallion.validation import (
    resolve_source_type,
    validate_and_normalize_record,
)

logger = logging.getLogger(__name__)


@dataclass
class SilverProcessingSummary:
    """Structured execution summary for Bronze -> Silver processing."""

    files_scanned: int = 0
    files_succeeded: int = 0
    files_failed: int = 0
    records_processed: int = 0
    records_inserted: int = 0
    records_updated: int = 0
    records_skipped: int = 0
    records_rejected: int = 0
    rejected_skipped: int = 0
    failed_files: list[str] = field(default_factory=list)


def _extract_utc_timestamp_str(obj: Any) -> str | None:
    if isinstance(obj, dict):
        utc_val = obj.get("utc")
        return str(utc_val) if utc_val else None
    if isinstance(obj, str) and obj.strip():
        return obj.strip()
    return None


def _extract_openaq_candidates(
    envelope: BronzeEnvelope,
) -> tuple[list[dict[str, Any]], str | None]:
    """Extract raw record candidates from an OpenAQ Bronze envelope."""
    raw = envelope.raw_response
    if isinstance(raw, dict):
        results = raw.get("results")
    elif isinstance(raw, list):
        results = raw
    else:
        return [], "OpenAQ raw_response must be a dict with 'results' or a list."

    if not isinstance(results, list):
        return [], "OpenAQ raw_response is missing a valid 'results' list."

    meta = envelope.request_metadata
    default_station_id = (
        str(meta["station_id"]) if meta.get("station_id") is not None else None
    )
    default_station_name = (
        str(meta["station_name"]) if meta.get("station_name") is not None else None
    )
    default_sensor_id = (
        str(meta["sensor_id"]) if meta.get("sensor_id") is not None else None
    )
    default_param = meta.get("parameter")

    candidates: list[dict[str, Any]] = []
    for item in results:
        if not isinstance(item, dict):
            candidates.append(
                {
                    "station_id": default_station_id,
                    "station_name": default_station_name,
                    "sensor_id": default_sensor_id,
                    "latitude": None,
                    "longitude": None,
                    "raw_parameter": default_param,
                    "raw_value": item,
                    "raw_unit": None,
                    "original_timestamp": None,
                    "default_tz": "UTC",
                    "raw_payload": item,
                }
            )
            continue

        param_obj = item.get("parameter") if isinstance(item.get("parameter"), dict) else {}
        period_obj = item.get("period") if isinstance(item.get("period"), dict) else {}
        dt_obj = item.get("datetime") if isinstance(item.get("datetime"), dict) else {}
        coords = item.get("coordinates") if isinstance(item.get("coordinates"), dict) else {}

        ts_str = (
            _extract_utc_timestamp_str(period_obj.get("datetimeTo"))
            or _extract_utc_timestamp_str(period_obj.get("datetimeFrom"))
            or _extract_utc_timestamp_str(dt_obj)
        )

        item_station = item.get("locationsId")
        item_sensor = item.get("sensorsId")
        candidates.append(
            {
                "station_id": str(item_station) if item_station is not None else default_station_id,
                "station_name": default_station_name,
                "sensor_id": str(item_sensor) if item_sensor is not None else default_sensor_id,
                "latitude": coords.get("latitude"),
                "longitude": coords.get("longitude"),
                "raw_parameter": param_obj.get("name") or default_param,
                "raw_value": item.get("value"),
                "raw_unit": param_obj.get("units"),
                "original_timestamp": ts_str,
                "default_tz": "UTC",
                "raw_payload": item,
            }
        )

    return candidates, None


def _extract_openmeteo_candidates(
    envelope: BronzeEnvelope,
) -> tuple[list[dict[str, Any]], str | None]:
    """Extract raw record candidates from an Open-Meteo Weather/AQ Bronze envelope."""
    raw = envelope.raw_response
    if not isinstance(raw, dict):
        return [], "Open-Meteo raw_response must be a JSON object."

    hourly = raw.get("hourly")
    if not isinstance(hourly, dict) or not isinstance(hourly.get("time"), list):
        return [], "Open-Meteo raw_response is missing hourly.time list."

    times = hourly["time"]
    hourly_units = raw.get("hourly_units") if isinstance(raw.get("hourly_units"), dict) else {}
    default_tz = (
        raw.get("timezone")
        if isinstance(raw.get("timezone"), str)
        else envelope.request_metadata.get("timezone")
    ) or "Asia/Kolkata"

    raw_lat = raw.get("latitude", envelope.request_metadata.get("latitude"))
    raw_lon = raw.get("longitude", envelope.request_metadata.get("longitude"))
    lat = float(raw_lat) if isinstance(raw_lat, (int, float)) else None
    lon = float(raw_lon) if isinstance(raw_lon, (int, float)) else None

    variable_names = [key for key in hourly.keys() if key != "time"]
    candidates: list[dict[str, Any]] = []

    for time_idx, raw_time in enumerate(times):
        time_str = None if raw_time is None else str(raw_time)
        for var_name in variable_names:
            series = hourly.get(var_name)
            if isinstance(series, list) and time_idx < len(series):
                val = series[time_idx]
            else:
                val = None
            raw_unit = hourly_units.get(var_name)
            candidates.append(
                {
                    "station_id": None,
                    "station_name": None,
                    "sensor_id": None,
                    "latitude": lat,
                    "longitude": lon,
                    "raw_parameter": var_name,
                    "raw_value": val,
                    "raw_unit": None if raw_unit is None else str(raw_unit),
                    "original_timestamp": time_str,
                    "default_tz": str(default_tz),
                    "raw_payload": {
                        "time": time_str,
                        "parameter": var_name,
                        "value": val,
                        "unit": raw_unit,
                    },
                }
            )

    return candidates, None


def _extract_candidates(
    envelope: BronzeEnvelope,
) -> tuple[list[dict[str, Any]], str | None]:
    if envelope.source == "openaq":
        return _extract_openaq_candidates(envelope)
    if envelope.source in ("openmeteo_weather", "openmeteo_air_quality"):
        return _extract_openmeteo_candidates(envelope)
    return [], f"Unsupported Bronze source: {envelope.source!r}"


class SilverProcessor:
    """Validates, normalizes, and persists Bronze envelopes into Silver tables."""

    def process_bronze_result(
        self,
        session: Session,
        read_result: BronzeReadResult,
    ) -> SilverProcessingSummary:
        """Process read Bronze envelopes and persist valid/rejected rows idempotently."""
        summary = SilverProcessingSummary(
            files_scanned=read_result.total_files_scanned,
            files_failed=len(read_result.failed_files),
            failed_files=[f"{err.file_path}: {err.reason}" for err in read_result.failed_files],
        )

        valid_rows: list[dict[str, Any]] = []
        rejected_rows: list[dict[str, Any]] = []

        for envelope in read_result.envelopes:
            candidates, struct_error = _extract_candidates(envelope)
            if struct_error is not None:
                summary.files_failed += 1
                summary.failed_files.append(f"{envelope.file_path}: {struct_error}")
                logger.warning(
                    "Skipping structurally invalid Bronze file %s: %s",
                    envelope.file_path,
                    struct_error,
                )
                continue

            summary.files_succeeded += 1
            source_type = resolve_source_type(
                envelope.source,
                declared_classification=envelope.data_classification,
            )
            bronze_file_str = str(envelope.file_path)

            for idx, item in enumerate(candidates):
                summary.records_processed += 1
                outcome = validate_and_normalize_record(
                    source=envelope.source,
                    source_type=source_type,
                    zone_id=envelope.zone_id,
                    zone_name=envelope.zone_name,
                    latitude=item["latitude"],
                    longitude=item["longitude"],
                    station_id=item["station_id"],
                    station_name=item["station_name"],
                    sensor_id=item["sensor_id"],
                    raw_parameter=item["raw_parameter"],
                    raw_value=item["raw_value"],
                    raw_unit=item["raw_unit"],
                    original_timestamp=item["original_timestamp"],
                    default_tz=item["default_tz"],
                    ingestion_timestamp_utc=envelope.ingestion_timestamp_utc,
                    run_id=envelope.run_id,
                    bronze_file=bronze_file_str,
                    record_index=idx,
                    raw_payload_json=json.dumps(item["raw_payload"], default=str),
                )
                if outcome.is_valid and outcome.normalized_row is not None:
                    valid_rows.append(outcome.normalized_row)
                elif outcome.rejected_row is not None:
                    rejected_rows.append(outcome.rejected_row)

        inserted, updated, skipped = upsert_silver_measurements(session, valid_rows)
        rej_inserted, rej_skipped = insert_rejected_records(session, rejected_rows)

        summary.records_inserted = inserted
        summary.records_updated = updated
        summary.records_skipped = skipped
        summary.records_rejected = rej_inserted
        summary.rejected_skipped = rej_skipped

        logger.info(
            "Silver processing complete: files(ok=%d, fail=%d), processed=%d, "
            "inserted=%d, updated=%d, skipped=%d, rejected_new=%d, rejected_skipped=%d.",
            summary.files_succeeded,
            summary.files_failed,
            summary.records_processed,
            summary.records_inserted,
            summary.records_updated,
            summary.records_skipped,
            summary.records_rejected,
            summary.rejected_skipped,
        )
        return summary
