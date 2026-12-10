"""Health check endpoints for AirPulse API v1."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy import Engine, inspect, text
from sqlalchemy.exc import SQLAlchemyError

from backend.app.api.dependencies import get_app_settings, get_db_engine
from backend.app.api.errors import COMMON_ERROR_RESPONSES
from backend.app.api.schemas import ComponentHealth, V1HealthResponse
from backend.app.config import Settings
from backend.app.models.data import VALID_SOURCE_TYPES

router = APIRouter(prefix="/api/v1", tags=["Health"], responses=COMMON_ERROR_RESPONSES)

_EXPECTED_TABLES = {
    "silver_measurements",
    "gold_hourly_air_quality",
    "gold_hourly_weather",
}


def _check_database_component(engine: Engine) -> ComponentHealth:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            tables = set(inspect(conn).get_table_names())
        missing_tables = sorted(_EXPECTED_TABLES - tables)
        if missing_tables:
            return ComponentHealth(
                status="degraded",
                details={
                    "connected": True,
                    "missing_tables": missing_tables,
                },
            )
        return ComponentHealth(
            status="healthy",
            details={
                "connected": True,
                "tables_verified": sorted(_EXPECTED_TABLES),
            },
        )
    except SQLAlchemyError:
        return ComponentHealth(
            status="unavailable",
            details={"connected": False},
        )


def _check_model_artifacts_component(models_dir: Path) -> ComponentHealth:
    if not models_dir.exists():
        return ComponentHealth(
            status="empty",
            details={"directory_exists": False, "latest_artifacts_found": 0},
        )
    latest_pointers = list(models_dir.glob("*/*/latest.json"))
    by_source = {
        st: len(list((models_dir / st).glob("*/latest.json")))
        if (models_dir / st).exists()
        else 0
        for st in VALID_SOURCE_TYPES
    }
    return ComponentHealth(
        status="healthy" if latest_pointers else "empty",
        details={
            "directory_exists": True,
            "latest_artifacts_found": len(latest_pointers),
            "by_source_type": by_source,
        },
    )


def _check_monitoring_component(monitoring_dir: Path) -> ComponentHealth:
    if not monitoring_dir.exists():
        return ComponentHealth(
            status="empty",
            details={"directory_exists": False, "saved_reports": 0},
        )
    reports = list(monitoring_dir.glob("model_monitoring_*.json"))
    return ComponentHealth(
        status="healthy" if reports else "empty",
        details={
            "directory_exists": True,
            "saved_reports": len(reports),
        },
    )


@router.get(
    "/health",
    response_model=V1HealthResponse,
    summary="Detailed API and component health check",
    description=(
        "Actively verifies database connectivity and schema availability, model artifact store "
        "presence, and saved M7 monitoring reports without returning blind healthy defaults."
    ),
)
def v1_health_check(
    settings: Settings = Depends(get_app_settings),
    engine: Engine = Depends(get_db_engine),
) -> V1HealthResponse:
    """Return verified component health metadata for AirPulse v1."""
    db_health = _check_database_component(engine)
    artifacts_health = _check_model_artifacts_component(Path(settings.model_artifacts_dir))
    monitoring_health = _check_monitoring_component(Path(settings.model_monitoring_dir))

    components: dict[str, Any] = {
        "database": db_health,
        "model_artifacts": artifacts_health,
        "monitoring_reports": monitoring_health,
    }
    overall_status = "healthy" if db_health.status == "healthy" else "degraded"

    return V1HealthResponse(
        status=overall_status,
        application=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
        checked_at_utc=datetime.now(timezone.utc).isoformat(),
        components=components,
    )
