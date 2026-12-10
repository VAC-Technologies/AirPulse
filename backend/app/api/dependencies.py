"""FastAPI dependency providers and shared validators for AirPulse."""

from collections.abc import Iterator

from fastapi import Request, status
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from backend.app.api.errors import AirPulseAPIError
from backend.app.config import Settings, get_settings
from backend.app.config.zones import ZONES_BY_ID
from backend.app.database.connection import create_db_engine, create_session_factory
from backend.app.models.artifacts import ModelArtifactStore
from backend.app.models.data import VALID_SOURCE_TYPES
from backend.app.models.estimators import SUPPORTED_MODEL_NAMES
from backend.app.monitoring.service import ModelMonitoringService


def get_app_settings(request: Request) -> Settings:
    """Return Settings attached to app.state or fallback to get_settings()."""
    stored = getattr(request.app.state, "settings", None)
    return stored if stored is not None else get_settings()


def get_db_engine(request: Request) -> Engine:
    """Lazily initialize and reuse a SQLAlchemy Engine bound to app.state."""
    engine = getattr(request.app.state, "db_engine", None)
    if engine is None:
        settings = get_app_settings(request)
        engine = create_db_engine(settings.database_url)
        request.app.state.db_engine = engine
        request.app.state.owns_db_engine = True
    return engine


def get_db_session_factory(request: Request) -> sessionmaker[Session]:
    """Return cached sessionmaker tied to app.state.db_engine."""
    factory = getattr(request.app.state, "db_session_factory", None)
    if factory is None:
        factory = create_session_factory(get_db_engine(request))
        request.app.state.db_session_factory = factory
    return factory


def get_db_session(request: Request) -> Iterator[Session]:
    """Yield a read-only/request-scoped SQLAlchemy session cleanly."""
    factory = get_db_session_factory(request)
    session = factory()
    try:
        yield session
    finally:
        session.close()


def get_artifact_store(request: Request) -> ModelArtifactStore:
    """Return ModelArtifactStore configured for app settings."""
    settings = get_app_settings(request)
    return ModelArtifactStore(settings.model_artifacts_dir)


def get_monitoring_service(request: Request) -> ModelMonitoringService:
    """Return M7 ModelMonitoringService bound to configured model and monitoring dirs."""
    settings = get_app_settings(request)
    return ModelMonitoringService(
        settings=settings,
        models_dir=settings.model_artifacts_dir,
        output_dir=settings.model_monitoring_dir,
    )


def validate_zone_id(zone_id: str) -> str:
    """Validate zone_id against centralized Bengaluru zones or raise HTTP 400."""
    cleaned = str(zone_id or "").strip()
    if cleaned not in ZONES_BY_ID:
        raise AirPulseAPIError(
            status_code=status.HTTP_400_BAD_REQUEST,
            code="invalid_zone",
            message=f"Unknown Bengaluru zone_id {zone_id!r}.",
            details={"allowed_zones": sorted(ZONES_BY_ID.keys())},
        )
    return cleaned


def validate_api_source_type(source_type: str) -> str:
    """Validate source_type strictly or raise HTTP 400."""
    cleaned = str(source_type or "").strip()
    if cleaned not in VALID_SOURCE_TYPES:
        raise AirPulseAPIError(
            status_code=status.HTTP_400_BAD_REQUEST,
            code="invalid_source_type",
            message=(
                f"Invalid source_type {source_type!r}. "
                f"Must be one of {list(VALID_SOURCE_TYPES)}."
            ),
            details={"allowed_source_types": list(VALID_SOURCE_TYPES)},
        )
    return cleaned


def validate_api_model_name(model_name: str) -> str:
    """Validate forecasting model name or raise HTTP 400."""
    cleaned = str(model_name or "").strip()
    if cleaned not in SUPPORTED_MODEL_NAMES:
        raise AirPulseAPIError(
            status_code=status.HTTP_400_BAD_REQUEST,
            code="invalid_model_name",
            message=(
                f"Unsupported model_name {model_name!r}. "
                f"Must be one of {list(SUPPORTED_MODEL_NAMES)}."
            ),
            details={"allowed_models": list(SUPPORTED_MODEL_NAMES)},
        )
    return cleaned
