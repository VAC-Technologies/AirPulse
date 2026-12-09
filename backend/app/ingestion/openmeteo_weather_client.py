"""Open-Meteo Weather Forecast API client for AirPulse."""

from collections.abc import Sequence
from contextlib import AbstractContextManager

import httpx

from backend.app.config import Settings, get_settings
from backend.app.config.zones import Zone
from backend.app.ingestion.http_client import managed_http_session
from backend.app.ingestion.openmeteo_common import (
    fetch_for_zones,
    fetch_openmeteo_hourly_for_zone,
)
from backend.app.ingestion.schemas import NormalizedFetchResult

DEFAULT_WEATHER_VARIABLES: tuple[str, ...] = (
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "surface_pressure",
    "precipitation",
)


class OpenMeteoWeatherClient:
    """Reusable client for the Open-Meteo Weather Forecast API (`/v1/forecast`)."""

    SOURCE_NAME = "openmeteo_weather"

    def __init__(
        self,
        base_url: str | None = None,
        connect_timeout: float | None = None,
        read_timeout: float | None = None,
        http_client: httpx.Client | None = None,
        settings: Settings | None = None,
    ) -> None:
        resolved_settings = settings or get_settings()
        self._base_url = (base_url or resolved_settings.openmeteo_weather_base_url).rstrip("/")
        self._connect_timeout = (
            connect_timeout if connect_timeout is not None else resolved_settings.http_connect_timeout
        )
        self._read_timeout = (
            read_timeout if read_timeout is not None else resolved_settings.http_read_timeout
        )
        self._http_client = http_client

    def session(self) -> AbstractContextManager[httpx.Client]:
        """Borrow or open a pooled httpx.Client session for batch zone fetches."""
        return managed_http_session(
            self,
            connect_timeout=self._connect_timeout,
            read_timeout=self._read_timeout,
        )

    def close(self) -> None:
        """Close the active httpx.Client if present."""
        if self._http_client is not None:
            self._http_client.close()
            self._http_client = None

    def fetch_zone_weather(
        self,
        zone: Zone,
        *,
        variables: Sequence[str] = DEFAULT_WEATHER_VARIABLES,
        forecast_days: int = 1,
    ) -> NormalizedFetchResult:
        """Fetch hourly meteorological forecast variables for a single Bengaluru zone."""
        return fetch_openmeteo_hourly_for_zone(
            source_name=self.SOURCE_NAME,
            endpoint_url=f"{self._base_url}/forecast",
            zone=zone,
            variables=variables,
            forecast_days=forecast_days,
            connect_timeout=self._connect_timeout,
            read_timeout=self._read_timeout,
            http_client=self._http_client,
            extra_metadata={"source_kind": "numerical_weather_forecast"},
        )

    def fetch_multiple_zones_weather(
        self,
        zones: Sequence[Zone] | None = None,
        *,
        variables: Sequence[str] = DEFAULT_WEATHER_VARIABLES,
        forecast_days: int = 1,
    ) -> dict[str, NormalizedFetchResult]:
        """Fetch hourly meteorological forecast variables across multiple Bengaluru zones."""
        with self.session():
            return fetch_for_zones(
                lambda zone: self.fetch_zone_weather(
                    zone,
                    variables=variables,
                    forecast_days=forecast_days,
                ),
                zones=zones,
            )
