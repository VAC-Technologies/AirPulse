"""Configuration settings for the AirPulse Streamlit frontend."""

from dataclasses import dataclass
import os

from dotenv import load_dotenv

load_dotenv()

DEFAULT_API_URL = "http://127.0.0.1:8000"
DEFAULT_API_TIMEOUT_SECONDS = 10.0

PAGE_ORDER: tuple[tuple[str, str, str], ...] = (
    ("overview", "Overview", "grid"),
    ("zone_explorer", "Zone Explorer", "map"),
    ("forecasting", "Forecasting", "activity"),
    ("model_monitoring", "Model Monitoring", "shield"),
    ("data_coverage", "Data Coverage", "database"),
    ("about", "About AirPulse", "info"),
)

SOURCE_TYPE_LABELS: dict[str, str] = {
    "ground_observation": "Ground Observations (OpenAQ)",
    "model_forecast": "Model Forecast (Open-Meteo AQ)",
}


def _parse_timeout(raw: str | None, default: float = DEFAULT_API_TIMEOUT_SECONDS) -> float:
    if not raw or not raw.strip():
        return default
    try:
        val = float(raw.strip())
    except ValueError:
        return default
    return val if val > 0.0 else default


@dataclass(frozen=True)
class FrontendConfig:
    """Typed runtime configuration loaded strictly from environment variables."""

    api_url: str = DEFAULT_API_URL
    api_timeout_seconds: float = DEFAULT_API_TIMEOUT_SECONDS
    app_title: str = "AirPulse"
    tagline: str = "Predicting tomorrow's pollution risks, one neighbourhood at a time."
    city_label: str = "Bengaluru, Karnataka, India"


def get_frontend_config() -> FrontendConfig:
    """Return frontend configuration resolved from AIRPULSE_API_URL and defaults."""
    raw_url = os.getenv("AIRPULSE_API_URL", DEFAULT_API_URL).strip() or DEFAULT_API_URL
    return FrontendConfig(
        api_url=raw_url.rstrip("/"),
        api_timeout_seconds=_parse_timeout(os.getenv("AIRPULSE_API_TIMEOUT_SECONDS")),
    )
