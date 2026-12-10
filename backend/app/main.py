"""FastAPI application entrypoint for AirPulse."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import Engine

from backend.app.api.errors import register_exception_handlers
from backend.app.api.routers import (
    data_router,
    forecast_router,
    health_router,
    models_router,
    monitoring_router,
)
from backend.app.config import Settings, get_settings

_OPENAPI_TAGS: list[dict[str, str]] = [
    {
        "name": "Health",
        "description": "Service liveness and verified component health checks.",
    },
    {
        "name": "Forecasting",
        "description": "3-hour PM2.5 prediction endpoints enforcing strict source isolation.",
    },
    {
        "name": "Models",
        "description": "Model artifact inventory, metadata, and production eligibility inspection.",
    },
    {
        "name": "Monitoring",
        "description": "Read-only M7 data quality, covariate drift, and model health reports.",
    },
    {
        "name": "Data",
        "description": "Configured Bengaluru geographical zones and Gold dataset coverage.",
    },
]


def create_app(
    app_settings: Settings | None = None,
    *,
    db_engine: Engine | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance cleanly."""
    resolved_settings = app_settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        try:
            yield
        finally:
            owned = bool(getattr(application.state, "owns_db_engine", False))
            engine = getattr(application.state, "db_engine", None)
            if owned and engine is not None:
                engine.dispose()

    application = FastAPI(
        title="AirPulse API",
        description=(
            "Backend API for AirPulse — a hyperlocal air quality and urban "
            "microclimate forecasting platform for Bengaluru."
        ),
        version=resolved_settings.app_version,
        openapi_tags=_OPENAPI_TAGS,
        lifespan=lifespan,
    )

    application.state.settings = resolved_settings
    application.state.db_engine = db_engine
    application.state.owns_db_engine = False

    # Never combine wildcard origins with credentials; filter out accidental '*' entries if safe
    cors_origins = [
        origin.strip()
        for origin in resolved_settings.api_cors_origins
        if origin.strip() and origin.strip() != "*"
    ]
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    register_exception_handlers(application)

    @application.get("/health", tags=["Health"])
    def health_check() -> dict[str, str]:
        """Return service health status and application metadata."""
        return {
            "status": "healthy",
            "application": resolved_settings.app_name,
            "version": resolved_settings.app_version,
        }

    application.include_router(health_router)
    application.include_router(forecast_router)
    application.include_router(models_router)
    application.include_router(monitoring_router)
    application.include_router(data_router)

    return application


app = create_app()
