"""Automated tests for centralized Bengaluru zone configuration."""

from zoneinfo import ZoneInfo

import pytest

from backend.app.config.zones import (
    BENGALURU_ZONES,
    get_all_zones,
    get_bengaluru_bbox,
    get_zone_by_id,
)

EXPECTED_ZONE_NAMES = {
    "Hebbal",
    "Yelahanka",
    "Peenya",
    "Rajajinagar",
    "Vijayanagar",
    "Central Bengaluru",
    "Whitefield",
    "Marathahalli",
    "Silk Board",
    "Electronic City",
}


def test_ten_bengaluru_zones_defined() -> None:
    """Verify exactly ten Bengaluru target zones are configured."""
    zones = get_all_zones()
    assert len(zones) == 10
    assert len(BENGALURU_ZONES) == 10
    assert {zone.name for zone in zones} == EXPECTED_ZONE_NAMES


def test_zone_ids_are_unique_and_lookup_works() -> None:
    """Verify all zone IDs are unique and resolvable via get_zone_by_id."""
    zones = get_all_zones()
    zone_ids = [zone.zone_id for zone in zones]
    assert len(zone_ids) == len(set(zone_ids))

    for zone in zones:
        assert get_zone_by_id(zone.zone_id) == zone

    with pytest.raises(KeyError):
        get_zone_by_id("nonexistent_zone")


def test_zone_coordinates_and_metadata_are_valid() -> None:
    """Verify all zone coordinates fall in valid WGS84 ranges and Bengaluru bounds."""
    for zone in get_all_zones():
        assert -90.0 <= zone.latitude <= 90.0
        assert -180.0 <= zone.longitude <= 180.0
        assert 12.5 <= zone.latitude <= 13.5
        assert 77.2 <= zone.longitude <= 78.0
        assert zone.city == "Bengaluru"
        assert zone.state == "Karnataka"
        assert zone.country == "India"


def test_zone_timezones_are_valid_asia_kolkata() -> None:
    """Verify every zone uses the valid Asia/Kolkata IANA timezone."""
    for zone in get_all_zones():
        assert zone.timezone == "Asia/Kolkata"
        tz = ZoneInfo(zone.timezone)
        assert tz.key == "Asia/Kolkata"


def test_bengaluru_bbox_covers_all_zones() -> None:
    """Verify computed bounding box encompasses all configured zone reference points."""
    min_lon, min_lat, max_lon, max_lat = get_bengaluru_bbox(padding_deg=0.1)
    assert min_lon < max_lon
    assert min_lat < max_lat
    for zone in get_all_zones():
        assert min_lon < zone.longitude < max_lon
        assert min_lat < zone.latitude < max_lat
