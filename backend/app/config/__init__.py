"""Application configuration package for AirPulse.

Loads environment variables via python-dotenv and exposes typed settings
with safe defaults for local development.
"""

from dataclasses import dataclass
from functools import lru_cache
import os

from dotenv import load_dotenv

load_dotenv()

APP_VERSION = "0.1.0"
_PLACEHOLDER_OPENAQ_KEY = "your_openaq_api_key_here"
DEFAULT_OPENAQ_BASE_URL = "https://api.openaq.org/v3"
DEFAULT_OPENMETEO_WEATHER_BASE_URL = "https://api.open-meteo.com/v1"
DEFAULT_OPENMETEO_AIR_QUALITY_BASE_URL = "https://air-quality-api.open-meteo.com/v1"
DEFAULT_FEATURE_LAG_HOURS: tuple[int, ...] = (1, 2, 3, 6, 12)
DEFAULT_FEATURE_ROLLING_WINDOWS: tuple[int, ...] = (3, 6, 12)
DEFAULT_WEATHER_SOURCE_PRIORITY: tuple[str, ...] = ("openmeteo_weather",)
DEFAULT_API_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:8501",
    "http://127.0.0.1:8501",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
)


def _normalize_optional_secret(raw_value: str | None, placeholder: str) -> str | None:
    """Return a stripped secret value, or None if unset, blank, or placeholder."""
    if not raw_value:
        return None
    cleaned = raw_value.strip()
    if not cleaned or cleaned == placeholder:
        return None
    return cleaned


def _parse_positive_int(env_name: str, default: int) -> int:
    """Parse a positive integer environment variable, falling back to default."""
    raw = os.getenv(env_name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = int(raw.strip())
    except ValueError:
        return default
    return parsed if parsed > 0 else default


def _parse_non_negative_int(env_name: str, default: int) -> int:
    """Parse a non-negative integer environment variable, falling back to default."""
    raw = os.getenv(env_name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = int(raw.strip())
    except ValueError:
        return default
    return parsed if parsed >= 0 else default


def _parse_positive_float(env_name: str, default: float) -> float:
    """Parse a positive float environment variable, falling back to default."""
    raw = os.getenv(env_name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = float(raw.strip())
    except ValueError:
        return default
    return parsed if parsed > 0.0 else default


def _parse_non_negative_float(env_name: str, default: float) -> float:
    """Parse a non-negative float environment variable, falling back to default."""
    raw = os.getenv(env_name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = float(raw.strip())
    except ValueError:
        return default
    return parsed if parsed >= 0.0 else default


def _parse_positive_int_tuple(env_name: str, default: tuple[int, ...]) -> tuple[int, ...]:
    """Parse a comma-separated tuple of positive integers, falling back to default."""
    raw = os.getenv(env_name)
    if raw is None or not raw.strip():
        return default
    values: list[int] = []
    for part in raw.split(","):
        cleaned = part.strip()
        if not cleaned:
            continue
        try:
            num = int(cleaned)
        except ValueError:
            return default
        if num <= 0:
            return default
        if num not in values:
            values.append(num)
    return tuple(sorted(values)) if values else default


def _parse_str_tuple(env_name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    """Parse a comma-separated tuple of non-empty strings, preserving order."""
    raw = os.getenv(env_name)
    if raw is None or not raw.strip():
        return default
    values: list[str] = []
    for part in raw.split(","):
        cleaned = part.strip()
        if cleaned and cleaned not in values:
            values.append(cleaned)
    return tuple(values) if values else default


@dataclass(frozen=True)
class Settings:
    """Runtime configuration settings for the AirPulse backend."""

    app_name: str
    app_env: str
    database_url: str
    app_version: str = APP_VERSION
    openaq_api_key: str | None = None
    openaq_base_url: str = DEFAULT_OPENAQ_BASE_URL
    openmeteo_weather_base_url: str = DEFAULT_OPENMETEO_WEATHER_BASE_URL
    openmeteo_air_quality_base_url: str = DEFAULT_OPENMETEO_AIR_QUALITY_BASE_URL
    http_connect_timeout: float = 5.0
    http_read_timeout: float = 15.0
    ingestion_interval_minutes: int = 15
    openaq_interval_minutes: int = 30
    openmeteo_weather_interval_minutes: int = 60
    openmeteo_air_quality_interval_minutes: int = 60
    medallion_interval_minutes: int = 60
    ingestion_overlap_minutes: int = 60
    ingestion_lookback_hours: int = 24
    ingestion_max_retries: int = 3
    ingestion_retry_backoff_seconds: float = 1.0
    ingestion_max_retry_delay_seconds: float = 60.0
    ingestion_retry_jitter_ratio: float = 0.2
    openaq_request_pace_seconds: float = 0.25
    bronze_data_dir: str = "data/bronze"
    bronze_max_seen_keys: int = 250_000
    openaq_coverage_radius_km: float = 10.0
    forecast_horizon_hours: int = 3
    feature_lag_hours: tuple[int, ...] = DEFAULT_FEATURE_LAG_HOURS
    feature_rolling_windows: tuple[int, ...] = DEFAULT_FEATURE_ROLLING_WINDOWS
    weather_source: str | None = None
    weather_source_priority: tuple[str, ...] = DEFAULT_WEATHER_SOURCE_PRIORITY
    eda_output_dir: str = "data/gold/eda"
    features_output_dir: str = "data/gold/features"
    monitoring_output_dir: str = "data/gold/monitoring"
    model_artifacts_dir: str = "models"
    forecast_embargo_hours: int = 3
    forecast_random_seed: int = 42
    forecast_min_sufficient_hours: int = 72
    forecast_min_r2_samples: int = 30
    mlflow_tracking_uri: str = "sqlite:///mlflow/mlflow.db"
    mlflow_artifact_dir: str = "mlflow/artifacts"
    mlflow_experiment_prefix: str = "airpulse_pm25_3h"
    model_monitoring_dir: str = "data/gold/monitoring/model_monitoring"
    monitoring_drift_psi_warning: float = 0.1
    monitoring_drift_psi_critical: float = 0.25
    monitoring_min_drift_ref_samples: int = 30
    monitoring_min_drift_curr_samples: int = 20
    monitoring_staleness_hours: float = 6.0
    api_cors_origins: tuple[str, ...] = DEFAULT_API_CORS_ORIGINS
    process_lock_dir: str = "data/bronze/_state/locks"

    @property
    def has_openaq_api_key(self) -> bool:
        """Return True when a non-placeholder OpenAQ API key is configured."""
        return bool(self.openaq_api_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings loaded from environment variables."""
    return Settings(
        app_name=os.getenv("APP_NAME", "AirPulse"),
        app_env=os.getenv("APP_ENV", "development"),
        database_url=os.getenv("DATABASE_URL", "sqlite:///./airpulse.db"),
        app_version=APP_VERSION,
        openaq_api_key=_normalize_optional_secret(
            os.getenv("OPENAQ_API_KEY"),
            _PLACEHOLDER_OPENAQ_KEY,
        ),
        openaq_base_url=os.getenv("OPENAQ_BASE_URL", DEFAULT_OPENAQ_BASE_URL).rstrip("/"),
        openmeteo_weather_base_url=os.getenv(
            "OPENMETEO_WEATHER_BASE_URL",
            DEFAULT_OPENMETEO_WEATHER_BASE_URL,
        ).rstrip("/"),
        openmeteo_air_quality_base_url=os.getenv(
            "OPENMETEO_AIR_QUALITY_BASE_URL",
            DEFAULT_OPENMETEO_AIR_QUALITY_BASE_URL,
        ).rstrip("/"),
        ingestion_interval_minutes=_parse_positive_int("INGESTION_INTERVAL_MINUTES", 15),
        openaq_interval_minutes=_parse_positive_int("OPENAQ_INTERVAL_MINUTES", 30),
        openmeteo_weather_interval_minutes=_parse_positive_int(
            "OPENMETEO_WEATHER_INTERVAL_MINUTES",
            60,
        ),
        openmeteo_air_quality_interval_minutes=_parse_positive_int(
            "OPENMETEO_AIR_QUALITY_INTERVAL_MINUTES",
            60,
        ),
        medallion_interval_minutes=_parse_positive_int("MEDALLION_INTERVAL_MINUTES", 60),
        ingestion_overlap_minutes=_parse_non_negative_int("INGESTION_OVERLAP_MINUTES", 60),
        ingestion_lookback_hours=_parse_positive_int("INGESTION_LOOKBACK_HOURS", 24),
        ingestion_max_retries=_parse_non_negative_int("INGESTION_MAX_RETRIES", 3),
        ingestion_retry_backoff_seconds=_parse_positive_float(
            "INGESTION_RETRY_BACKOFF_SECONDS",
            1.0,
        ),
        ingestion_max_retry_delay_seconds=_parse_positive_float(
            "INGESTION_MAX_RETRY_DELAY_SECONDS",
            60.0,
        ),
        ingestion_retry_jitter_ratio=min(
            1.0,
            _parse_non_negative_float("INGESTION_RETRY_JITTER_RATIO", 0.2),
        ),
        openaq_request_pace_seconds=_parse_non_negative_float(
            "OPENAQ_REQUEST_PACE_SECONDS",
            0.25,
        ),
        bronze_data_dir=os.getenv("BRONZE_DATA_DIR", "data/bronze").strip() or "data/bronze",
        bronze_max_seen_keys=_parse_positive_int("BRONZE_MAX_SEEN_KEYS", 250_000),
        openaq_coverage_radius_km=_parse_positive_float("OPENAQ_COVERAGE_RADIUS_KM", 10.0),
        forecast_horizon_hours=_parse_positive_int("FORECAST_HORIZON_HOURS", 3),
        feature_lag_hours=_parse_positive_int_tuple(
            "FEATURE_LAG_HOURS",
            DEFAULT_FEATURE_LAG_HOURS,
        ),
        feature_rolling_windows=_parse_positive_int_tuple(
            "FEATURE_ROLLING_WINDOWS",
            DEFAULT_FEATURE_ROLLING_WINDOWS,
        ),
        weather_source=(os.getenv("WEATHER_SOURCE", "").strip() or None),
        weather_source_priority=_parse_str_tuple(
            "WEATHER_SOURCE_PRIORITY",
            DEFAULT_WEATHER_SOURCE_PRIORITY,
        ),
        eda_output_dir=os.getenv("EDA_OUTPUT_DIR", "data/gold/eda").strip() or "data/gold/eda",
        features_output_dir=(
            os.getenv("FEATURES_OUTPUT_DIR", "data/gold/features").strip()
            or "data/gold/features"
        ),
        monitoring_output_dir=(
            os.getenv("MONITORING_OUTPUT_DIR", "data/gold/monitoring").strip()
            or "data/gold/monitoring"
        ),
        model_artifacts_dir=(
            os.getenv("MODEL_ARTIFACTS_DIR", "models").strip()
            or "models"
        ),
        forecast_embargo_hours=_parse_positive_int("FORECAST_EMBARGO_HOURS", 3),
        forecast_random_seed=_parse_non_negative_int("FORECAST_RANDOM_SEED", 42),
        forecast_min_sufficient_hours=_parse_positive_int("FORECAST_MIN_SUFFICIENT_HOURS", 72),
        forecast_min_r2_samples=_parse_positive_int("FORECAST_MIN_R2_SAMPLES", 30),
        mlflow_tracking_uri=(
            os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow/mlflow.db").strip()
            or "sqlite:///mlflow/mlflow.db"
        ),
        mlflow_artifact_dir=(
            os.getenv("MLFLOW_ARTIFACT_DIR", "mlflow/artifacts").strip()
            or "mlflow/artifacts"
        ),
        mlflow_experiment_prefix=(
            os.getenv("MLFLOW_EXPERIMENT_PREFIX", "airpulse_pm25_3h").strip()
            or "airpulse_pm25_3h"
        ),
        model_monitoring_dir=(
            os.getenv(
                "MODEL_MONITORING_DIR",
                "data/gold/monitoring/model_monitoring",
            ).strip()
            or "data/gold/monitoring/model_monitoring"
        ),
        monitoring_drift_psi_warning=_parse_positive_float(
            "MONITORING_DRIFT_PSI_WARNING",
            0.1,
        ),
        monitoring_drift_psi_critical=_parse_positive_float(
            "MONITORING_DRIFT_PSI_CRITICAL",
            0.25,
        ),
        monitoring_min_drift_ref_samples=_parse_positive_int(
            "MONITORING_MIN_DRIFT_REF_SAMPLES",
            30,
        ),
        monitoring_min_drift_curr_samples=_parse_positive_int(
            "MONITORING_MIN_DRIFT_CURR_SAMPLES",
            20,
        ),
        monitoring_staleness_hours=_parse_positive_float(
            "MONITORING_STALENESS_HOURS",
            6.0,
        ),
        api_cors_origins=_parse_str_tuple(
            "API_CORS_ORIGINS",
            DEFAULT_API_CORS_ORIGINS,
        ),
        process_lock_dir=(
            os.getenv("PROCESS_LOCK_DIR", "data/bronze/_state/locks").strip()
            or "data/bronze/_state/locks"
        ),
    )


settings = get_settings()
