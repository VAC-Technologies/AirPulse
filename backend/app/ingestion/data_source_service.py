"""Unified data source facade for AirPulse Milestone 1."""

from collections.abc import Sequence
from datetime import datetime

from backend.app.config import Settings, get_settings
from backend.app.config.zones import Zone
from backend.app.ingestion.coverage import audit_bengaluru_coverage
from backend.app.ingestion.openaq_client import OpenAQClient
from backend.app.ingestion.openmeteo_air_quality_client import OpenMeteoAirQualityClient
from backend.app.ingestion.openmeteo_weather_client import OpenMeteoWeatherClient
from backend.app.ingestion.schemas import CoverageAuditReport, NormalizedFetchResult


class DataSourceService:
    """Coordinates OpenAQ and Open-Meteo clients without mixing transport or storage."""

    def __init__(
        self,
        *,
        openaq_client: OpenAQClient | None = None,
        weather_client: OpenMeteoWeatherClient | None = None,
        air_quality_client: OpenMeteoAirQualityClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        resolved_settings = settings or get_settings()
        self.openaq_client = openaq_client or OpenAQClient(settings=resolved_settings)
        self.weather_client = weather_client or OpenMeteoWeatherClient(settings=resolved_settings)
        self.air_quality_client = air_quality_client or OpenMeteoAirQualityClient(
            settings=resolved_settings
        )

    def fetch_station_coverage(
        self,
        *,
        zones: Sequence[Zone] | None = None,
        search_radius_km: float = 10.0,
        bbox_padding_deg: float = 0.25,
    ) -> CoverageAuditReport:
        """Audit OpenAQ monitoring station coverage across Bengaluru target zones."""
        return audit_bengaluru_coverage(
            self.openaq_client,
            zones=zones,
            search_radius_km=search_radius_km,
            bbox_padding_deg=bbox_padding_deg,
        )

    def fetch_latest_station_measurements(
        self,
        location_id: int,
        *,
        zone: Zone | None = None,
        sensor_parameter_map: dict[int, tuple[str, str | None]] | None = None,
    ) -> NormalizedFetchResult:
        """Fetch latest snapshot measurements for an OpenAQ station."""
        return self.openaq_client.get_latest_measurements(
            location_id,
            zone=zone,
            sensor_parameter_map=sensor_parameter_map,
        )

    def fetch_sensor_measurements(
        self,
        sensor_id: int,
        datetime_from: datetime | str,
        datetime_to: datetime | str,
        *,
        zone: Zone | None = None,
        station_id: int | None = None,
    ) -> NormalizedFetchResult:
        """Fetch historical or windowed OpenAQ measurements for a specific sensor."""
        return self.openaq_client.get_sensor_measurements(
            sensor_id,
            datetime_from,
            datetime_to,
            zone=zone,
            station_id=station_id,
        )

    def fetch_weather_for_zone(
        self,
        zone: Zone,
        *,
        forecast_days: int = 1,
    ) -> NormalizedFetchResult:
        """Fetch hourly meteorological forecast variables for one Bengaluru zone."""
        return self.weather_client.fetch_zone_weather(zone, forecast_days=forecast_days)

    def fetch_weather_for_all_zones(
        self,
        *,
        zones: Sequence[Zone] | None = None,
        forecast_days: int = 1,
    ) -> dict[str, NormalizedFetchResult]:
        """Fetch hourly meteorological forecast variables across configured zones."""
        return self.weather_client.fetch_multiple_zones_weather(
            zones=zones,
            forecast_days=forecast_days,
        )

    def fetch_air_quality_forecast_for_zone(
        self,
        zone: Zone,
        *,
        forecast_days: int = 1,
    ) -> NormalizedFetchResult:
        """Fetch hourly model-generated air-quality forecast data for one zone."""
        return self.air_quality_client.fetch_zone_air_quality(zone, forecast_days=forecast_days)

    def fetch_air_quality_forecast_for_all_zones(
        self,
        *,
        zones: Sequence[Zone] | None = None,
        forecast_days: int = 1,
    ) -> dict[str, NormalizedFetchResult]:
        """Fetch hourly model-generated air-quality forecast data across configured zones."""
        return self.air_quality_client.fetch_multiple_zones_air_quality(
            zones=zones,
            forecast_days=forecast_days,
        )
