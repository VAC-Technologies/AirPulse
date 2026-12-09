"""Common normalized schemas for AirPulse external data ingestion."""

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class DataClassification(str, Enum):
    """Explicit classification of measurement or forecast data origin/state."""

    GROUND_OBSERVATION = "ground_observation"
    MODEL_FORECAST = "model_forecast"
    MISSING_DATA = "missing_data"
    API_FAILURE = "api_failure"


class FetchStatus(str, Enum):
    """Outcome status of an external API fetch operation."""

    SUCCESS = "success"
    EMPTY = "empty"
    MISSING_API_KEY = "missing_api_key"
    API_FAILURE = "api_failure"


class APIErrorInfo(BaseModel):
    """Structured error details for failed or unconfigured API calls."""

    error_type: str
    message: str
    status_code: int | None = None
    retry_after_seconds: float | None = None


class NormalizedRecord(BaseModel):
    """Unified record schema across air-quality observations and weather/AQ forecasts."""

    source: str
    zone_id: str | None = None
    zone_name: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    parameter: str
    value: float | None = None
    unit: str | None = None
    timestamp: datetime | None = None
    retrieved_at: datetime
    station_id: int | str | None = None
    sensor_id: int | str | None = None
    data_type: DataClassification
    metadata: dict[str, Any] = Field(default_factory=dict)


class NormalizedFetchResult(BaseModel):
    """Structured result envelope returned by ingestion clients."""

    source: str
    status: FetchStatus
    data_classification: DataClassification
    retrieved_at: datetime
    zone_id: str | None = None
    zone_name: str | None = None
    records: list[NormalizedRecord] = Field(default_factory=list)
    error: APIErrorInfo | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    raw_response: dict[str, Any] | list[dict[str, Any]] | None = None

    @property
    def is_success(self) -> bool:
        """Return True when the API call succeeded (even if zero records matched)."""
        return self.status in (FetchStatus.SUCCESS, FetchStatus.EMPTY)


class OpenAQSensorInfo(BaseModel):
    """Normalized metadata for an OpenAQ sensor attached to a location."""

    sensor_id: int
    name: str
    parameter_id: int | None = None
    parameter_name: str
    parameter_units: str | None = None
    parameter_display_name: str | None = None
    datetime_first: datetime | None = None
    datetime_last: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class OpenAQLocationInfo(BaseModel):
    """Normalized metadata for an OpenAQ v3 monitoring location."""

    location_id: int
    name: str
    locality: str | None = None
    timezone: str | None = None
    country_code: str | None = None
    country_name: str | None = None
    provider_name: str | None = None
    owner_name: str | None = None
    is_mobile: bool | None = None
    is_monitor: bool | None = None
    latitude: float | None = None
    longitude: float | None = None
    sensors: list[OpenAQSensorInfo] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class OpenAQLocationsResult(BaseModel):
    """Result envelope for OpenAQ v3 location queries."""

    status: FetchStatus
    retrieved_at: datetime
    locations: list[OpenAQLocationInfo] = Field(default_factory=list)
    error: APIErrorInfo | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_success(self) -> bool:
        """Return True when the API request completed without failure."""
        return self.status in (FetchStatus.SUCCESS, FetchStatus.EMPTY)


class OpenAQSensorsResult(BaseModel):
    """Result envelope for OpenAQ v3 sensor listing queries."""

    status: FetchStatus
    retrieved_at: datetime
    location_id: int
    sensors: list[OpenAQSensorInfo] = Field(default_factory=list)
    error: APIErrorInfo | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_success(self) -> bool:
        """Return True when the API request completed without failure."""
        return self.status in (FetchStatus.SUCCESS, FetchStatus.EMPTY)


class CoverageStatus(str, Enum):
    """Station coverage classification for a Bengaluru target zone."""

    AVAILABLE_WITHIN_RADIUS = "station_within_radius"
    OUTSIDE_SEARCH_RADIUS = "station_outside_radius"
    NO_STATION_FOUND = "no_station_found"
    UNVERIFIED = "unverified"


class ZoneCoverageResult(BaseModel):
    """Coverage audit outcome for a single target zone."""

    zone_id: str
    zone_name: str
    zone_latitude: float
    zone_longitude: float
    coverage_status: CoverageStatus
    search_radius_km: float
    nearest_station_id: int | None = None
    nearest_station_name: str | None = None
    nearest_station_latitude: float | None = None
    nearest_station_longitude: float | None = None
    distance_km: float | None = None
    provider_name: str | None = None
    owner_name: str | None = None
    pollutants: list[str] = Field(default_factory=list)
    stations_within_radius_count: int = 0
    notes: str


class CoverageAuditReport(BaseModel):
    """Aggregated OpenAQ station coverage audit across target zones."""

    audited_at: datetime
    search_radius_km: float
    bbox: tuple[float, float, float, float]
    openaq_status: FetchStatus
    total_stations_discovered: int
    zones: list[ZoneCoverageResult]
    error: APIErrorInfo | None = None


class IngestionTaskStatus(str, Enum):
    """Outcome status for a zone, source, or full ingestion cycle."""

    SUCCESS = "success"
    PARTIAL_SUCCESS = "partial_success"
    FAILED = "failed"


class ZoneIngestionSummary(BaseModel):
    """Execution metadata and counts for one source-zone ingestion task."""

    run_id: str
    source: str
    zone_id: str
    zone_name: str
    started_at: datetime
    completed_at: datetime
    duration_seconds: float
    status: IngestionTaskStatus
    records_fetched: int = 0
    records_written: int = 0
    duplicates_skipped: int = 0
    attempts: int = 1
    http_429_count: int = 0
    http_error_count: int = 0
    retry_count: int = 0
    bronze_file: str | None = None
    error: APIErrorInfo | None = None
    limitations: list[str] = Field(default_factory=list)


class SourceIngestionSummary(BaseModel):
    """Aggregated execution summary for one data provider across target zones."""

    run_id: str
    source: str
    started_at: datetime
    completed_at: datetime
    duration_seconds: float
    status: IngestionTaskStatus
    zones_succeeded: int = 0
    zones_partial: int = 0
    zones_failed: int = 0
    total_records_fetched: int = 0
    total_records_written: int = 0
    total_duplicates_skipped: int = 0
    unique_sensors_fetched: int = 0
    sensor_cache_hits: int = 0
    http_429_count: int = 0
    http_error_count: int = 0
    retry_count: int = 0
    zone_summaries: list[ZoneIngestionSummary] = Field(default_factory=list)
    error: APIErrorInfo | None = None
    limitations: list[str] = Field(default_factory=list)


class IngestionCycleSummary(BaseModel):
    """Top-level execution summary for a full or filtered ingestion cycle."""

    run_id: str
    started_at: datetime
    completed_at: datetime
    duration_seconds: float
    status: IngestionTaskStatus
    sources: dict[str, SourceIngestionSummary] = Field(default_factory=dict)
    skipped_due_to_overlap: bool = False
