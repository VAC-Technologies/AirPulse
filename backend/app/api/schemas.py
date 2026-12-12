"""Pydantic v2 request and response schemas for AirPulse FastAPI endpoints."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

SourceTypeLiteral = Literal["ground_observation", "model_forecast"]
ModelNameLiteral = Literal["persistence", "linear_regression", "random_forest"]


class ErrorDetail(BaseModel):
    """Structured error detail payload returned by all AirPulse error handlers."""

    code: str = Field(..., description="Machine-readable error identifier.")
    message: str = Field(..., description="Safe human-readable description of the error.")
    status_code: int = Field(..., description="HTTP status code.")
    details: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional structured context without secrets or stack traces.",
    )


class ErrorResponse(BaseModel):
    """Top-level consistent error response envelope."""

    error: ErrorDetail

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "error": {
                    "code": "model_artifact_not_found",
                    "message": "No trained artifact exists for source_type='ground_observation', model_name='random_forest'.",
                    "status_code": 404,
                    "details": {
                        "source_type": "ground_observation",
                        "model_name": "random_forest",
                    },
                }
            }
        }
    )


class ComponentHealth(BaseModel):
    """Health check result for an individual backend dependency."""

    status: str = Field(..., description="Component status: healthy, degraded, empty, or unavailable.")
    details: dict[str, Any] = Field(default_factory=dict)


class V1HealthResponse(BaseModel):
    """Detailed component-level health response for GET /api/v1/health."""

    status: str = Field(..., description="Overall service status: healthy or degraded.")
    application: str
    version: str
    environment: str
    checked_at_utc: str
    components: dict[str, ComponentHealth]


class ForecastRequest(BaseModel):
    """Request payload for POST /api/v1/forecast."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "zone_id": "central_bengaluru",
                "source_type": "ground_observation",
                "model_name": "random_forest",
                "model_version": "latest",
                "horizon_hours": 3,
                "features": {
                    "timestamp_utc": "2026-12-10T12:00:00Z",
                    "pm2_5_current": 48.2,
                    "temperature_2m": 25.1,
                    "relative_humidity_2m": 58.0,
                    "wind_speed_10m": 3.2,
                },
            }
        },
    )

    zone_id: str = Field(..., min_length=1, description="Configured Bengaluru zone ID.")
    source_type: SourceTypeLiteral = Field(
        ...,
        description="Strict source classification: ground_observation or model_forecast.",
    )
    model_name: ModelNameLiteral = Field(
        default="random_forest",
        description="Forecasting model line to invoke.",
    )
    model_version: str = Field(
        default="latest",
        min_length=1,
        description="Artifact version identifier or 'latest'.",
    )
    horizon_hours: int = Field(
        default=3,
        ge=1,
        le=24,
        description="Forecast horizon in hours (currently only 3h is supported).",
    )
    timestamp_utc: str | None = Field(
        default=None,
        description="Optional exact origin timestamp (UTC ISO) when reading Gold features.",
    )
    features: dict[str, Any] | None = Field(
        default=None,
        description="Optional feature dictionary for direct inference; if omitted, uses latest Gold features.",
    )
    evaluation_only: bool = Field(
        default=False,
        description=(
            "Explicit opt-in to invoke non-production-eligible models (e.g., early_pilot or "
            "benchmark_only persistence) for evaluation."
        ),
    )


class ForecastResponse(BaseModel):
    """3-hour PM2.5 prediction response backed by PM25Predictor."""

    zone_id: str
    origin_timestamp_utc: str
    prediction_timestamp_utc: str
    horizon_hours: int
    source_type: SourceTypeLiteral
    predicted_pm2_5: float
    unit: str
    model_name: str
    model_version: str
    production_eligible: bool
    quality_status: str = "unknown"
    pilot_eligible: bool = False
    evaluation_only: bool = False
    feature_source: str = Field(..., description="'request_payload' or 'gold_database'.")
    uncovered_zones: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ModelDetailResponse(BaseModel):
    """Detailed artifact, loadability, evaluation, and eligibility report for a single model."""

    model_name: str
    source_type: SourceTypeLiteral
    status: str
    artifact_exists: bool
    metadata_valid: bool
    load_succeeded: bool
    source_type_compatible: bool
    feature_compatible: bool
    has_sufficient_evaluation_evidence: bool
    production_eligible: bool
    quality_status: str = "unknown"
    pilot_eligible: bool = False
    quality_reasons: list[str] = Field(default_factory=list)
    degradation_status: str
    model_version: str | None = None
    training_timestamp_utc: str | None = None
    horizon_hours: int | None = None
    feature_columns: list[str] = Field(default_factory=list)
    zones_trained: list[str] = Field(default_factory=list)
    uncovered_zones: list[str] = Field(default_factory=list)
    data_time_range: dict[str, Any] | None = None
    dataset_row_counts: dict[str, Any] | None = None
    evaluation_metrics: dict[str, Any] | None = None
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class SourceModelsResponse(BaseModel):
    """Model inventory and readiness summary for one isolated source_type."""

    source_type: SourceTypeLiteral
    status: str
    models_dir: str
    available_model_count: int
    production_eligible_count: int
    unhealthy_model_count: int
    degradation_status: str
    models: dict[str, ModelDetailResponse]
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class AllModelsCatalogResponse(BaseModel):
    """Separated model inventories for ground_observation and model_forecast."""

    sources: dict[str, SourceModelsResponse]


class MonitoringReportResponse(BaseModel):
    """Saved M7 monitoring report envelope for a single source_type."""

    monitoring_timestamp_utc: str
    source_type: SourceTypeLiteral
    overall_status: str
    accuracy_evaluation_status: str
    data_sufficiency: dict[str, Any]
    data_quality: dict[str, Any]
    drift: dict[str, Any]
    prediction_health: dict[str, Any]
    model_health: dict[str, Any]
    zones: dict[str, Any]
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)


class MonitoringLatestAllResponse(BaseModel):
    """Latest saved monitoring reports keyed strictly by source_type."""

    reports: dict[str, MonitoringReportResponse]
    missing_sources: list[str] = Field(default_factory=list)


class MonitoringHistoryItem(BaseModel):
    """Summary entry for a persisted M7 monitoring snapshot."""

    file: str
    monitoring_timestamp_utc: str | None = None
    source_type: str | None = None
    overall_status: str | None = None
    data_sufficiency_status: str | None = None
    data_quality_status: str | None = None
    drift_status: str | None = None
    prediction_status: str | None = None
    model_health_status: str | None = None
    warning_count: int = 0
    error_count: int = 0


class MonitoringHistoryResponse(BaseModel):
    """List of saved historical monitoring snapshots."""

    count: int
    source_type_filter: str | None = None
    reports: list[MonitoringHistoryItem]


class ZoneInfoSchema(BaseModel):
    """Configured Bengaluru geographical zone metadata."""

    zone_id: str
    name: str
    latitude: float
    longitude: float
    city: str
    state: str
    country: str
    timezone: str


class ZonesListResponse(BaseModel):
    """All configured Bengaluru target zones with coordinate caveat."""

    count: int
    coordinate_note: str
    zones: list[ZoneInfoSchema]


class ZoneCoverageItem(BaseModel):
    """Observed Gold hourly coverage stats for one zone under a single source_type."""

    zone_id: str
    zone_name: str
    hourly_pm25_rows: int
    distinct_pm25_hours: int
    earliest_pm25_utc: str | None = None
    latest_pm25_utc: str | None = None
    has_pm25_coverage: bool


class SourceCoverageSummary(BaseModel):
    """Source-isolated Gold coverage overview across all 10 zones."""

    source_type: SourceTypeLiteral
    sources_present: list[str]
    total_pm25_rows: int
    distinct_hours: int
    earliest_utc: str | None = None
    latest_utc: str | None = None
    covered_zones_count: int
    uncovered_zones: list[str]
    by_zone: dict[str, ZoneCoverageItem]


class DataCoverageResponse(BaseModel):
    """Strict source-separated Gold data and weather coverage response."""

    evaluated_at_utc: str
    total_configured_zones: int
    sources: dict[str, SourceCoverageSummary]
    weather_coverage: dict[str, Any]
    latest_collection_health_report_utc: str | None = None


class ObservedMetricPoint(BaseModel):
    """Single Gold hourly measurement point preserving provenance and units."""

    zone_id: str
    zone_name: str
    hour_utc: str
    parameter: str
    avg_value: float
    unit: str
    source: str
    source_type: SourceTypeLiteral


class ZoneLatestSnapshot(BaseModel):
    """Latest verified air-quality and weather measurements for one zone and source_type."""

    zone_id: str
    zone_name: str
    pm2_5: ObservedMetricPoint | None = None
    pm10: ObservedMetricPoint | None = None


class SourceObservationsBlock(BaseModel):
    """Source-isolated air quality observations for Overview and Zone Explorer."""

    source_type: SourceTypeLiteral
    latest_observation_utc: str | None = None
    latest_by_zone: dict[str, ZoneLatestSnapshot]
    hourly_series: list[ObservedMetricPoint] = Field(default_factory=list)


class DataObservationsResponse(BaseModel):
    """Verified Gold air-quality and weather series strictly separated by source_type."""

    retrieved_at_utc: str
    zone_filter: str | None = None
    limit_hours: int
    sources: dict[str, SourceObservationsBlock]
    weather_latest_by_zone: dict[str, dict[str, ObservedMetricPoint]] = Field(default_factory=dict)
    weather_hourly_series: list[ObservedMetricPoint] = Field(default_factory=list)
