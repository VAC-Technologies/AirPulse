"""Station coverage audit for Bengaluru target zones using OpenAQ v3 metadata."""

from collections.abc import Sequence
import math

from backend.app.config.zones import Zone, get_all_zones, get_bengaluru_bbox
from backend.app.ingestion.http_client import utc_now
from backend.app.ingestion.openaq_client import OpenAQClient
from backend.app.ingestion.schemas import (
    CoverageAuditReport,
    CoverageStatus,
    FetchStatus,
    OpenAQLocationInfo,
    ZoneCoverageResult,
)

EARTH_RADIUS_KM = 6371.0


def haversine_distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometres between two WGS84 points."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(delta_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return EARTH_RADIUS_KM * c


def _station_pollutants(station: OpenAQLocationInfo) -> list[str]:
    """Return sorted unique pollutant parameter names measured at a station."""
    return sorted(
        {
            sensor.parameter_name
            for sensor in station.sensors
            if sensor.parameter_name and sensor.parameter_name != "unknown"
        }
    )


def audit_bengaluru_coverage(
    openaq_client: OpenAQClient,
    *,
    zones: Sequence[Zone] | None = None,
    search_radius_km: float = 10.0,
    bbox_padding_deg: float = 0.25,
    max_pages: int = 5,
) -> CoverageAuditReport:
    """Audit OpenAQ station coverage around the configured Bengaluru target zones.

    Args:
        openaq_client: Configured OpenAQ v3 client instance.
        zones: Target zones to audit (defaults to all 10 Bengaluru zones).
        search_radius_km: Maximum distance (km) from a zone reference coordinate
            within which a monitoring station is classified as providing local coverage.
            Stations farther than this radius are reported as outside the search
            radius and are NOT automatically assigned to the zone.
        bbox_padding_deg: Geographic padding (degrees) applied around the outer
            zone reference points when querying OpenAQ `/v3/locations`.
        max_pages: Maximum OpenAQ result pages to retrieve during discovery.

    Returns:
        CoverageAuditReport distinguishing stations within radius, outside radius,
        missing stations, and unverified coverage caused by OpenAQ unavailability.
    """
    if search_radius_km <= 0:
        raise ValueError("search_radius_km must be positive.")

    target_zones = tuple(zones) if zones is not None else get_all_zones()
    audited_at = utc_now()
    bbox = get_bengaluru_bbox(target_zones, padding_deg=bbox_padding_deg)

    locations_result = openaq_client.find_locations(bbox=bbox, limit=100, max_pages=max_pages)

    if not locations_result.is_success:
        error_reason = (
            locations_result.error.message
            if locations_result.error
            else "OpenAQ API unavailable."
        )
        zone_results = [
            ZoneCoverageResult(
                zone_id=zone.zone_id,
                zone_name=zone.name,
                zone_latitude=zone.latitude,
                zone_longitude=zone.longitude,
                coverage_status=CoverageStatus.UNVERIFIED,
                search_radius_km=search_radius_km,
                notes=f"Coverage could not be verified: {error_reason}",
            )
            for zone in target_zones
        ]
        return CoverageAuditReport(
            audited_at=audited_at,
            search_radius_km=search_radius_km,
            bbox=bbox,
            openaq_status=locations_result.status,
            total_stations_discovered=0,
            zones=zone_results,
            error=locations_result.error,
        )

    geocoded_stations = [
        station
        for station in locations_result.locations
        if station.latitude is not None and station.longitude is not None
    ]

    if not geocoded_stations:
        zone_results = [
            ZoneCoverageResult(
                zone_id=zone.zone_id,
                zone_name=zone.name,
                zone_latitude=zone.latitude,
                zone_longitude=zone.longitude,
                coverage_status=CoverageStatus.NO_STATION_FOUND,
                search_radius_km=search_radius_km,
                notes="No geocoded OpenAQ monitoring stations found in the Bengaluru search area.",
            )
            for zone in target_zones
        ]
        return CoverageAuditReport(
            audited_at=audited_at,
            search_radius_km=search_radius_km,
            bbox=bbox,
            openaq_status=locations_result.status,
            total_stations_discovered=len(locations_result.locations),
            zones=zone_results,
        )

    zone_results = []
    for zone in target_zones:
        distances: list[tuple[float, OpenAQLocationInfo]] = [
            (
                haversine_distance_km(
                    zone.latitude,
                    zone.longitude,
                    float(station.latitude),
                    float(station.longitude),
                ),
                station,
            )
            for station in geocoded_stations
        ]
        distances.sort(key=lambda item: item[0])
        nearest_distance, nearest_station = distances[0]
        within_radius_count = sum(1 for dist, _ in distances if dist <= search_radius_km)

        if nearest_distance <= search_radius_km:
            coverage_status = CoverageStatus.AVAILABLE_WITHIN_RADIUS
            notes = (
                f"Station found {nearest_distance:.2f} km from zone reference point "
                f"(within {search_radius_km:.1f} km search radius)."
            )
        else:
            coverage_status = CoverageStatus.OUTSIDE_SEARCH_RADIUS
            notes = (
                f"Nearest station is {nearest_distance:.2f} km away, outside the "
                f"{search_radius_km:.1f} km search radius; not assigned as local coverage."
            )

        zone_results.append(
            ZoneCoverageResult(
                zone_id=zone.zone_id,
                zone_name=zone.name,
                zone_latitude=zone.latitude,
                zone_longitude=zone.longitude,
                coverage_status=coverage_status,
                search_radius_km=search_radius_km,
                nearest_station_id=nearest_station.location_id,
                nearest_station_name=nearest_station.name,
                nearest_station_latitude=nearest_station.latitude,
                nearest_station_longitude=nearest_station.longitude,
                distance_km=round(nearest_distance, 3),
                provider_name=nearest_station.provider_name,
                owner_name=nearest_station.owner_name,
                pollutants=_station_pollutants(nearest_station),
                stations_within_radius_count=within_radius_count,
                notes=notes,
            )
        )

    return CoverageAuditReport(
        audited_at=audited_at,
        search_radius_km=search_radius_km,
        bbox=bbox,
        openaq_status=locations_result.status,
        total_stations_discovered=len(locations_result.locations),
        zones=zone_results,
    )
