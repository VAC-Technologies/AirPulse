"""FastAPI application entrypoint for AirPulse."""

from fastapi import FastAPI

from backend.app.config import Settings, get_settings


def create_app(app_settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = app_settings or get_settings()

    application = FastAPI(
        title="AirPulse API",
        description=(
            "Backend API for AirPulse — a hyperlocal air quality and urban "
            "microclimate forecasting platform for Bengaluru."
        ),
        version=resolved_settings.app_version,
    )

    @application.get("/health", tags=["Health"])
    def health_check() -> dict[str, str]:
        """Return service health status and application metadata."""
        return {
            "status": "healthy",
            "application": resolved_settings.app_name,
            "version": resolved_settings.app_version,
        }

    return application


app = create_app()
