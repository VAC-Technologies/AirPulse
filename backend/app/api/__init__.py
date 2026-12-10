"""API package exposing AirPulse schemas, error handlers, dependencies, and v1 routers."""

from backend.app.api.errors import COMMON_ERROR_RESPONSES, AirPulseAPIError, register_exception_handlers
from backend.app.api.routers import (
    data_router,
    forecast_router,
    health_router,
    models_router,
    monitoring_router,
)

__all__ = [
    "AirPulseAPIError",
    "COMMON_ERROR_RESPONSES",
    "data_router",
    "forecast_router",
    "health_router",
    "models_router",
    "monitoring_router",
    "register_exception_handlers",
]
