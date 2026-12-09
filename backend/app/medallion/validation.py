"""Silver layer validation, parameter/unit normalization, and deterministic keys."""

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import math
from typing import Any

from backend.app.ingestion.http_client import parse_timestamp

PARAMETER_ALIASES: dict[str, str] = {
    "pm25": "pm2_5",
    "pm2.5": "pm2_5",
    "pm2_5": "pm2_5",
    "pm10": "pm10",
    "no2": "nitrogen_dioxide",
    "nitrogen_dioxide": "nitrogen_dioxide",
    "so2": "sulphur_dioxide",
    "sulphur_dioxide": "sulphur_dioxide",
    "sulfur_dioxide": "sulphur_dioxide",
    "o3": "ozone",
    "ozone": "ozone",
    "co": "carbon_monoxide",
    "carbon_monoxide": "carbon_monoxide",
    "european_aqi": "european_aqi",
    "us_aqi": "us_aqi",
    "temperature_2m": "temperature_2m",
    "relative_humidity_2m": "relative_humidity_2m",
    "wind_speed_10m": "wind_speed_10m",
    "wind_direction_10m": "wind_direction_10m",
    "surface_pressure": "surface_pressure",
    "precipitation": "precipitation",
}

AIR_QUALITY_PARAMETERS: frozenset[str] = frozenset(
    {
        "pm2_5",
        "pm10",
        "nitrogen_dioxide",
        "sulphur_dioxide",
        "ozone",
        "carbon_monoxide",
        "european_aqi",
        "us_aqi",
    }
)

WEATHER_PARAMETERS: frozenset[str] = frozenset(
    {
        "temperature_2m",
        "relative_humidity_2m",
        "wind_speed_10m",
        "wind_direction_10m",
        "surface_pressure",
        "precipitation",
    }
)

UNIT_ALIASES: dict[str, str] = {
    "µg/m³": "ug/m3",
    "μg/m³": "ug/m3",
    "µg/m3": "ug/m3",
    "μg/m3": "ug/m3",
    "ug/m3": "ug/m3",
    "ug/m^3": "ug/m3",
    "mg/m³": "mg/m3",
    "mg/m3": "mg/m3",
    "ppm": "ppm",
    "ppb": "ppb",
    "°c": "degC",
    "celsius": "degC",
    "degc": "degC",
    "%": "%",
    "percent": "%",
    "km/h": "km/h",
    "kmh": "km/h",
    "m/s": "m/s",
    "°": "deg",
    "deg": "deg",
    "degrees": "deg",
    "hpa": "hPa",
    "mm": "mm",
    "eaqi": "EAQI",
    "usaqi": "USAQI",
}

# Reasonable physical validity ranges; values outside these bounds are rejected.
PARAMETER_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "pm2_5": (0.0, 2000.0),
    "pm10": (0.0, 5000.0),
    "nitrogen_dioxide": (0.0, 5000.0),
    "sulphur_dioxide": (0.0, 5000.0),
    "ozone": (0.0, 2000.0),
    "carbon_monoxide": (0.0, 100000.0),
    "european_aqi": (0.0, 1000.0),
    "us_aqi": (0.0, 1000.0),
    "temperature_2m": (-60.0, 60.0),
    "relative_humidity_2m": (0.0, 100.0),
    "wind_speed_10m": (0.0, 300.0),
    "wind_direction_10m": (0.0, 360.0),
    "surface_pressure": (300.0, 1100.0),
    "precipitation": (0.0, 1000.0),
}

SOURCE_TYPE_BY_SOURCE: dict[str, str] = {
    "openaq": "ground_observation",
    "openmeteo_weather": "model_forecast",
    "openmeteo_air_quality": "model_forecast",
}


@dataclass(frozen=True)
class ValidationOutcome:
    """Result of validating and normalizing one candidate Silver record."""

    is_valid: bool
    normalized_row: dict[str, Any] | None = None
    rejected_row: dict[str, Any] | None = None


def normalize_parameter_name(raw_parameter: str | None) -> str | None:
    """Normalize provider pollutant/weather parameter names to canonical identifiers."""
    if not isinstance(raw_parameter, str):
        return None
    cleaned = raw_parameter.strip().lower().replace(" ", "_")
    if not cleaned:
        return None
    return PARAMETER_ALIASES.get(cleaned, cleaned)


def normalize_unit(raw_unit: str | None) -> str | None:
    """Standardize measurement unit strings while preserving unknown explicit units."""
    if raw_unit is None:
        return None
    cleaned = str(raw_unit).strip()
    if not cleaned:
        return None
    return UNIT_ALIASES.get(cleaned.lower(), cleaned)


def normalize_timestamp_utc(
    raw_timestamp: str | None,
    *,
    default_tz: str | None = None,
) -> datetime | None:
    """Parse a timestamp string and convert it to timezone-aware UTC."""
    parsed = parse_timestamp(raw_timestamp, default_tz=default_tz)
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def build_silver_record_key(
    *,
    source: str,
    source_type: str,
    zone_id: str,
    station_id: str | None,
    sensor_id: str | None,
    parameter: str,
    observed_at_utc: datetime,
) -> str:
    """Build deterministic SHA-256 natural key for Silver upsert/dedup."""
    ts_iso = observed_at_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    canonical = "|".join(
        [
            source,
            source_type,
            zone_id,
            "" if station_id is None else station_id,
            "" if sensor_id is None else sensor_id,
            parameter,
            ts_iso,
        ]
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_rejection_key(
    *,
    bronze_file: str,
    record_index: int,
    source: str,
    zone_id: str | None,
    raw_parameter: str | None,
    original_timestamp: str | None,
    rejection_reason: str,
) -> str:
    """Build deterministic SHA-256 key so rejected records remain idempotent on rerun."""
    canonical = "|".join(
        [
            bronze_file,
            str(record_index),
            source,
            zone_id or "",
            raw_parameter or "",
            original_timestamp or "",
            rejection_reason,
        ]
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def resolve_source_type(source: str, declared_classification: str | None = None) -> str | None:
    """Determine authoritative source classification (`ground_observation` vs `model_forecast`)."""
    if source in SOURCE_TYPE_BY_SOURCE:
        return SOURCE_TYPE_BY_SOURCE[source]
    if declared_classification in ("ground_observation", "model_forecast"):
        return declared_classification
    return None


def validate_and_normalize_record(
    *,
    source: str,
    source_type: str | None,
    zone_id: str,
    zone_name: str,
    latitude: float | None,
    longitude: float | None,
    station_id: str | None,
    station_name: str | None,
    sensor_id: str | None,
    raw_parameter: str | None,
    raw_value: Any,
    raw_unit: str | None,
    original_timestamp: str | None,
    default_tz: str | None,
    ingestion_timestamp_utc: datetime,
    run_id: str,
    bronze_file: str,
    record_index: int,
    raw_payload_json: str,
) -> ValidationOutcome:
    """Validate and normalize one raw Bronze record into a Silver row or rejected row."""

    def _reject(reason: str) -> ValidationOutcome:
        return ValidationOutcome(
            is_valid=False,
            rejected_row={
                "rejection_key": build_rejection_key(
                    bronze_file=bronze_file,
                    record_index=record_index,
                    source=source,
                    zone_id=zone_id,
                    raw_parameter=raw_parameter,
                    original_timestamp=original_timestamp,
                    rejection_reason=reason,
                ),
                "source": source,
                "source_type": source_type,
                "zone_id": zone_id,
                "station_id": station_id,
                "sensor_id": sensor_id,
                "raw_parameter": raw_parameter,
                "raw_value": None if raw_value is None else str(raw_value)[:255],
                "raw_unit": raw_unit,
                "original_timestamp": original_timestamp,
                "rejection_reason": reason[:255],
                "raw_payload_json": raw_payload_json,
                "run_id": run_id,
                "bronze_file": bronze_file,
                "ingestion_timestamp_utc": ingestion_timestamp_utc,
            },
        )

    if source_type not in ("ground_observation", "model_forecast"):
        return _reject(f"Unsupported or ambiguous source_type: {source_type!r}")

    normalized_param = normalize_parameter_name(raw_parameter)
    if normalized_param is None:
        return _reject("Missing or blank parameter name.")

    if not original_timestamp:
        return _reject("Missing observation/forecast timestamp.")

    observed_at_utc = normalize_timestamp_utc(original_timestamp, default_tz=default_tz)
    if observed_at_utc is None:
        return _reject(f"Unparseable timestamp: {original_timestamp!r}")

    normalized_unit = normalize_unit(raw_unit)

    if raw_value is None:
        return ValidationOutcome(
            is_valid=True,
            normalized_row={
                "record_key": build_silver_record_key(
                    source=source,
                    source_type=source_type,
                    zone_id=zone_id,
                    station_id=station_id,
                    sensor_id=sensor_id,
                    parameter=normalized_param,
                    observed_at_utc=observed_at_utc,
                ),
                "source": source,
                "source_type": source_type,
                "zone_id": zone_id,
                "zone_name": zone_name,
                "latitude": latitude,
                "longitude": longitude,
                "station_id": station_id,
                "station_name": station_name,
                "sensor_id": sensor_id,
                "parameter": normalized_param,
                "raw_parameter": str(raw_parameter),
                "value": None,
                "unit": normalized_unit,
                "raw_unit": raw_unit,
                "is_missing": True,
                "validation_status": "missing",
                "validation_notes": "Provider value was null; preserved explicitly without imputation.",
                "observed_at_utc": observed_at_utc,
                "original_timestamp": original_timestamp,
                "ingestion_timestamp_utc": ingestion_timestamp_utc,
                "run_id": run_id,
                "bronze_file": bronze_file,
            },
        )

    if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
        return _reject(f"Non-numeric measurement value: {raw_value!r}")

    numeric_value = float(raw_value)
    if not math.isfinite(numeric_value):
        return _reject(f"Non-finite measurement value: {raw_value!r}")

    bounds = PARAMETER_BOUNDS.get(normalized_param)
    if bounds is not None:
        lower, upper = bounds
        if lower is not None and numeric_value < lower:
            return _reject(
                f"Value {numeric_value} below physical minimum {lower} for {normalized_param}."
            )
        if upper is not None and numeric_value > upper:
            return _reject(
                f"Value {numeric_value} above physical maximum {upper} for {normalized_param}."
            )

    return ValidationOutcome(
        is_valid=True,
        normalized_row={
            "record_key": build_silver_record_key(
                source=source,
                source_type=source_type,
                zone_id=zone_id,
                station_id=station_id,
                sensor_id=sensor_id,
                parameter=normalized_param,
                observed_at_utc=observed_at_utc,
            ),
            "source": source,
            "source_type": source_type,
            "zone_id": zone_id,
            "zone_name": zone_name,
            "latitude": latitude,
            "longitude": longitude,
            "station_id": station_id,
            "station_name": station_name,
            "sensor_id": sensor_id,
            "parameter": normalized_param,
            "raw_parameter": str(raw_parameter),
            "value": numeric_value,
            "unit": normalized_unit,
            "raw_unit": raw_unit,
            "is_missing": False,
            "validation_status": "valid",
            "validation_notes": None,
            "observed_at_utc": observed_at_utc,
            "original_timestamp": original_timestamp,
            "ingestion_timestamp_utc": ingestion_timestamp_utc,
            "run_id": run_id,
            "bronze_file": bronze_file,
        },
    )
