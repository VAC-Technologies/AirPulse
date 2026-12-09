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
    ingestion_overlap_minutes: int = 60
    ingestion_lookback_hours: int = 24
    ingestion_max_retries: int = 3
    ingestion_retry_backoff_seconds: float = 1.0
    bronze_data_dir: str = "data/bronze"
    openaq_coverage_radius_km: float = 10.0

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
        ingestion_overlap_minutes=_parse_non_negative_int("INGESTION_OVERLAP_MINUTES", 60),
        ingestion_lookback_hours=_parse_positive_int("INGESTION_LOOKBACK_HOURS", 24),
        ingestion_max_retries=_parse_non_negative_int("INGESTION_MAX_RETRIES", 3),
        ingestion_retry_backoff_seconds=_parse_positive_float(
            "INGESTION_RETRY_BACKOFF_SECONDS",
            1.0,
        ),
        bronze_data_dir=os.getenv("BRONZE_DATA_DIR", "data/bronze").strip() or "data/bronze",
        openaq_coverage_radius_km=_parse_positive_float("OPENAQ_COVERAGE_RADIUS_KM", 10.0),
    )


settings = get_settings()
