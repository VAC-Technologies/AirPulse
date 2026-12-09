"""Application configuration loader for AirPulse.

Loads environment variables via python-dotenv and exposes typed settings
with safe defaults for local development.
"""

from dataclasses import dataclass
from functools import lru_cache
import os

from dotenv import load_dotenv

load_dotenv()

APP_VERSION = "0.1.0"


@dataclass(frozen=True)
class Settings:
    """Runtime configuration settings for the AirPulse backend."""

    app_name: str
    app_env: str
    database_url: str
    app_version: str = APP_VERSION


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings loaded from environment variables."""
    return Settings(
        app_name=os.getenv("APP_NAME", "AirPulse"),
        app_env=os.getenv("APP_ENV", "development"),
        database_url=os.getenv("DATABASE_URL", "sqlite:///./airpulse.db"),
        app_version=APP_VERSION,
    )


settings = get_settings()
