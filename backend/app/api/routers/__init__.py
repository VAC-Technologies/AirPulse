"""Modular FastAPI v1 routers for AirPulse."""

from backend.app.api.routers.data import router as data_router
from backend.app.api.routers.forecast import router as forecast_router
from backend.app.api.routers.health import router as health_router
from backend.app.api.routers.models import router as models_router
from backend.app.api.routers.monitoring import router as monitoring_router

__all__ = [
    "data_router",
    "forecast_router",
    "health_router",
    "models_router",
    "monitoring_router",
]
