"""Manual connectivity verification script for AirPulse Milestone 1 data sources.

Run from the project root:
    python scripts/test_data_sources.py
    python scripts/test_data_sources.py --zone central_bengaluru --audit-coverage
"""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import get_settings  # noqa: E402
from backend.app.config.zones import ZONES_BY_ID, get_bengaluru_bbox, get_zone_by_id  # noqa: E402
from backend.app.ingestion.data_source_service import DataSourceService  # noqa: E402
from backend.app.ingestion.schemas import FetchStatus, NormalizedFetchResult  # noqa: E402


def _summarize_fetch(label: str, result: NormalizedFetchResult) -> bool:
    """Print a concise non-secret summary of a NormalizedFetchResult and return success bool."""
    if not result.is_success:
        err = result.error.message if result.error else "Unknown error"
        print(f"[FAIL] {label}: status={result.status.value} error={err}")
        return False

    non_null = [r for r in result.records if r.value is not None]
    sample_text = "no non-null records"
    if non_null:
        first = non_null[0]
        ts = first.timestamp.isoformat() if first.timestamp else "n/a"
        unit = f" {first.unit}" if first.unit else ""
        sample_text = f"{first.parameter}={first.value}{unit} @ {ts}"

    print(
        f"[OK]   {label}: status={result.status.value}, "
        f"classification={result.data_classification.value}, "
        f"records={len(result.records)}, non_null={len(non_null)}, sample=({sample_text})"
    )
    return True


def main() -> int:
    """Execute manual connectivity checks for OpenAQ and Open-Meteo APIs."""
    parser = argparse.ArgumentParser(description="Verify AirPulse M1 external API connectivity.")
    parser.add_argument(
        "--zone",
        default="central_bengaluru",
        choices=sorted(ZONES_BY_ID.keys()),
        help="Single configured Bengaluru zone ID to test first (default: central_bengaluru).",
    )
    parser.add_argument(
        "--audit-coverage",
        action="store_true",
        help="Also run the 10-zone OpenAQ Bengaluru station coverage audit (requires OPENAQ_API_KEY).",
    )
    parser.add_argument(
        "--require-openaq",
        action="store_true",
        help="Exit non-zero if OPENAQ_API_KEY is not configured.",
    )
    args = parser.parse_args()

    settings = get_settings()
    zone = get_zone_by_id(args.zone)
    service = DataSourceService(settings=settings)

    print(f"AirPulse M1 Connectivity Check — Target Zone: {zone.name} ({zone.zone_id})")
    print(f"Approximate Reference Coords: ({zone.latitude}, {zone.longitude}) [{zone.timezone}]")
    print(f"OpenAQ API Key Configured: {'yes' if settings.has_openaq_api_key else 'no'}")
    print("-" * 72)

    all_ok = True

    # 1. OpenAQ connectivity check (only when API key is configured)
    if settings.has_openaq_api_key:
        zone_bbox = get_bengaluru_bbox((zone,), padding_deg=0.10)
        loc_result = service.openaq_client.find_locations(bbox=zone_bbox, limit=5, max_pages=1)
        if loc_result.is_success:
            sample_loc = (
                f"{loc_result.locations[0].name} (id={loc_result.locations[0].location_id})"
                if loc_result.locations
                else "none in local bbox"
            )
            print(
                f"[OK]   OpenAQ v3 (/locations): status={loc_result.status.value}, "
                f"locations_returned={len(loc_result.locations)}, sample=({sample_loc})"
            )
        else:
            err = loc_result.error.message if loc_result.error else "Unknown error"
            print(f"[FAIL] OpenAQ v3 (/locations): status={loc_result.status.value} error={err}")
            all_ok = False

        if args.audit_coverage:
            report = service.fetch_station_coverage(search_radius_km=10.0)
            print(
                f"[INFO] OpenAQ Coverage Audit: status={report.openaq_status.value}, "
                f"stations_discovered={report.total_stations_discovered}, bbox={report.bbox}"
            )
            for z in report.zones:
                dist = f"{z.distance_km:.2f} km" if z.distance_km is not None else "n/a"
                station = z.nearest_station_name or "none"
                pollutants = ", ".join(z.pollutants) if z.pollutants else "n/a"
                print(
                    f"       - {z.zone_name:18s} | {z.coverage_status.value:23s} | "
                    f"nearest={station} ({dist}) | pollutants=[{pollutants}]"
                )
            if report.openaq_status == FetchStatus.API_FAILURE:
                all_ok = False
    else:
        msg = "OPENAQ_API_KEY is missing or placeholder; OpenAQ check skipped."
        if args.require_openaq:
            print(f"[FAIL] OpenAQ v3: {msg}")
            all_ok = False
        else:
            print(f"[SKIP] OpenAQ v3: {msg}")

    # 2. Open-Meteo Weather API check (single zone)
    weather_result = service.fetch_weather_for_zone(zone, forecast_days=1)
    if not _summarize_fetch(f"Open-Meteo Weather ({zone.zone_id})", weather_result):
        all_ok = False

    # 3. Open-Meteo Air Quality API check (single zone)
    aq_result = service.fetch_air_quality_forecast_for_zone(zone, forecast_days=1)
    if not _summarize_fetch(f"Open-Meteo Air Quality ({zone.zone_id})", aq_result):
        all_ok = False

    print("-" * 72)
    print(f"Overall Connectivity Result: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
