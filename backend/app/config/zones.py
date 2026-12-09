"""Centralized geographical zone configuration for Bengaluru target areas.

IMPORTANT:
The latitude and longitude values defined in this module are approximate
geographical reference points for the ten target Bengaluru zones. They do NOT
represent physical air-quality monitoring station coordinates, and no claim is
made that a monitoring station exists at or near any specific reference point.
"""

from pydantic import BaseModel, ConfigDict, Field


class Zone(BaseModel):
    """Target geographical zone metadata for AirPulse."""

    model_config = ConfigDict(frozen=True)

    zone_id: str = Field(..., min_length=1, description="Unique identifier for the zone.")
    name: str = Field(..., min_length=1, description="Human-readable zone name.")
    latitude: float = Field(
        ...,
        ge=-90.0,
        le=90.0,
        description="Approximate reference point latitude (WGS84).",
    )
    longitude: float = Field(
        ...,
        ge=-180.0,
        le=180.0,
        description="Approximate reference point longitude (WGS84).",
    )
    city: str = Field(default="Bengaluru", min_length=1)
    state: str = Field(default="Karnataka", min_length=1)
    country: str = Field(default="India", min_length=1)
    timezone: str = Field(default="Asia/Kolkata", min_length=1)


# Approximate geographical reference coordinates for the 10 Bengaluru target zones.
BENGALURU_ZONES: tuple[Zone, ...] = (
    Zone(
        zone_id="hebbal",
        name="Hebbal",
        latitude=13.0358,
        longitude=77.5970,
    ),
    Zone(
        zone_id="yelahanka",
        name="Yelahanka",
        latitude=13.1007,
        longitude=77.5963,
    ),
    Zone(
        zone_id="peenya",
        name="Peenya",
        latitude=13.0285,
        longitude=77.5197,
    ),
    Zone(
        zone_id="rajajinagar",
        name="Rajajinagar",
        latitude=12.9982,
        longitude=77.5530,
    ),
    Zone(
        zone_id="vijayanagar",
        name="Vijayanagar",
        latitude=12.9719,
        longitude=77.5330,
    ),
    Zone(
        zone_id="central_bengaluru",
        name="Central Bengaluru",
        latitude=12.9716,
        longitude=77.5946,
    ),
    Zone(
        zone_id="whitefield",
        name="Whitefield",
        latitude=12.9698,
        longitude=77.7500,
    ),
    Zone(
        zone_id="marathahalli",
        name="Marathahalli",
        latitude=12.9591,
        longitude=77.6974,
    ),
    Zone(
        zone_id="silk_board",
        name="Silk Board",
        latitude=12.9177,
        longitude=77.6238,
    ),
    Zone(
        zone_id="electronic_city",
        name="Electronic City",
        latitude=12.8452,
        longitude=77.6602,
    ),
)

ZONES_BY_ID: dict[str, Zone] = {zone.zone_id: zone for zone in BENGALURU_ZONES}


def get_all_zones() -> tuple[Zone, ...]:
    """Return all configured Bengaluru target zones."""
    return BENGALURU_ZONES


def get_zone_by_id(zone_id: str) -> Zone:
    """Return a configured zone by its unique ID, raising KeyError if unknown."""
    if zone_id not in ZONES_BY_ID:
        raise KeyError(f"Unknown Bengaluru zone_id: {zone_id!r}")
    return ZONES_BY_ID[zone_id]


def get_bengaluru_bbox(
    zones: tuple[Zone, ...] | list[Zone] = BENGALURU_ZONES,
    padding_deg: float = 0.25,
) -> tuple[float, float, float, float]:
    """Compute a (min_lon, min_lat, max_lon, max_lat) bounding box around zones.

    Args:
        zones: Target zones used to derive the geographic extent.
        padding_deg: Degrees added to each edge to include nearby stations outside
            the outermost zone reference centroids.

    Returns:
        Tuple of (min_longitude, min_latitude, max_longitude, max_latitude)
        rounded to 4 decimal places as expected by OpenAQ v3 bbox queries.
    """
    if not zones:
        raise ValueError("At least one zone is required to compute a bounding box.")
    if padding_deg < 0:
        raise ValueError("padding_deg must be non-negative.")

    min_lat = max(-90.0, min(z.latitude for z in zones) - padding_deg)
    max_lat = min(90.0, max(z.latitude for z in zones) + padding_deg)
    min_lon = max(-180.0, min(z.longitude for z in zones) - padding_deg)
    max_lon = min(180.0, max(z.longitude for z in zones) + padding_deg)
    return (
        round(min_lon, 4),
        round(min_lat, 4),
        round(max_lon, 4),
        round(max_lat, 4),
    )
