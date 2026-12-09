"""Database engine, session management, ORM models, and repositories for AirPulse."""

from backend.app.database.connection import (
    create_db_engine,
    create_session_factory,
    normalize_database_url,
    session_scope,
)
from backend.app.database.models import (
    Base,
    GoldHourlyAirQuality,
    GoldHourlyWeather,
    GoldZoneSummary,
    MedallionRun,
    SilverMeasurement,
    SilverRejectedRecord,
    init_db,
)

__all__ = [
    "Base",
    "GoldHourlyAirQuality",
    "GoldHourlyWeather",
    "GoldZoneSummary",
    "MedallionRun",
    "SilverMeasurement",
    "SilverRejectedRecord",
    "create_db_engine",
    "create_session_factory",
    "init_db",
    "normalize_database_url",
    "session_scope",
]
