"""Milestone 2 automated ingestion orchestrator for AirPulse."""

from collections.abc import Callable, Sequence
from datetime import datetime, timedelta, timezone
import logging
import time
import uuid

from backend.app.config import Settings, get_settings
from backend.app.config.zones import Zone, get_all_zones, get_bengaluru_bbox
from backend.app.ingestion.bronze_storage import BronzeStorage
from backend.app.ingestion.coverage import haversine_distance_km
from backend.app.ingestion.http_client import utc_now
from backend.app.ingestion.openaq_client import OpenAQClient
from backend.app.ingestion.openmeteo_air_quality_client import OpenMeteoAirQualityClient
from backend.app.ingestion.openmeteo_weather_client import OpenMeteoWeatherClient
from backend.app.ingestion.retry import RetryPolicy, execute_with_retry, redact_secrets
from backend.app.ingestion.schemas import (
    APIErrorInfo,
    FetchStatus,
    IngestionCycleSummary,
    IngestionTaskStatus,
    NormalizedFetchResult,
    OpenAQLocationInfo,
    OpenAQSensorInfo,
    SourceIngestionSummary,
    ZoneIngestionSummary,
)

logger = logging.getLogger(__name__)

VALID_SOURCES: tuple[str, ...] = (
    OpenAQClient.SOURCE_NAME,
    OpenMeteoWeatherClient.SOURCE_NAME,
    OpenMeteoAirQualityClient.SOURCE_NAME,
)


def _aggregate_source_status(zone_summaries: Sequence[ZoneIngestionSummary]) -> IngestionTaskStatus:
    """Compute source-level status from per-zone ingestion summaries."""
    if not zone_summaries:
        return IngestionTaskStatus.FAILED
    statuses = {summary.status for summary in zone_summaries}
    if statuses == {IngestionTaskStatus.SUCCESS}:
        return IngestionTaskStatus.SUCCESS
    if statuses == {IngestionTaskStatus.FAILED}:
        return IngestionTaskStatus.FAILED
    return IngestionTaskStatus.PARTIAL_SUCCESS


def _aggregate_cycle_status(
    source_summaries: Sequence[SourceIngestionSummary],
) -> IngestionTaskStatus:
    """Compute cycle-level status from independent source summaries."""
    if not source_summaries:
        return IngestionTaskStatus.FAILED
    statuses = {summary.status for summary in source_summaries}
    if statuses == {IngestionTaskStatus.SUCCESS}:
        return IngestionTaskStatus.SUCCESS
    if statuses == {IngestionTaskStatus.FAILED}:
        return IngestionTaskStatus.FAILED
    return IngestionTaskStatus.PARTIAL_SUCCESS


class IngestionOrchestrator:
    """Coordinates independent Bronze ingestion across OpenAQ and Open-Meteo."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        openaq_client: OpenAQClient | None = None,
        weather_client: OpenMeteoWeatherClient | None = None,
        air_quality_client: OpenMeteoAirQualityClient | None = None,
        bronze_storage: BronzeStorage | None = None,
        retry_policy: RetryPolicy | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], datetime] = utc_now,
    ) -> None:
        self.settings = settings or get_settings()
        self.openaq_client = openaq_client or OpenAQClient(settings=self.settings)
        self.weather_client = weather_client or OpenMeteoWeatherClient(settings=self.settings)
        self.air_quality_client = air_quality_client or OpenMeteoAirQualityClient(
            settings=self.settings
        )
        secrets = (self.settings.openaq_api_key,) if self.settings.openaq_api_key else ()
        self.bronze_storage = bronze_storage or BronzeStorage(
            base_dir=self.settings.bronze_data_dir,
            secrets_to_redact=secrets,
        )
        self.retry_policy = retry_policy or RetryPolicy(
            max_retries=self.settings.ingestion_max_retries,
            base_delay_seconds=self.settings.ingestion_retry_backoff_seconds,
        )
        self._sleep_fn = sleep_fn
        self._clock_fn = clock_fn

    def _sanitize_error(self, error: APIErrorInfo | None) -> APIErrorInfo | None:
        if error is None:
            return None
        secrets = (self.settings.openaq_api_key,) if self.settings.openaq_api_key else ()
        return APIErrorInfo(
            error_type=error.error_type,
            message=str(redact_secrets(error.message, extra_secrets=secrets)),
            status_code=error.status_code,
        )

    def _resolve_station_sensors(
        self,
        station: OpenAQLocationInfo,
    ) -> tuple[list[OpenAQSensorInfo], int, APIErrorInfo | None]:
        """Use embedded location sensors or fetch `/locations/{id}/sensors` with retry."""
        if station.sensors:
            return station.sensors, 1, None
        sensors_result, attempts = execute_with_retry(
            lambda: self.openaq_client.get_location_sensors(station.location_id),
            policy=self.retry_policy,
            extract_error=lambda res: res.error,
            sleep_fn=self._sleep_fn,
            operation_name=f"openaq_sensors_{station.location_id}",
        )
        return sensors_result.sensors, attempts, sensors_result.error

    def _ingest_openaq_zone(
        self,
        *,
        zone: Zone,
        run_id: str,
        stations: Sequence[OpenAQLocationInfo],
        now_utc: datetime,
    ) -> ZoneIngestionSummary:
        """Ingest incremental sensor measurements for one Bengaluru zone."""
        started_at = self._clock_fn()
        t0 = time.monotonic()

        nearby_stations = [
            station
            for station in stations
            if station.latitude is not None
            and station.longitude is not None
            and haversine_distance_km(
                zone.latitude,
                zone.longitude,
                float(station.latitude),
                float(station.longitude),
            )
            <= self.settings.openaq_coverage_radius_km
        ]

        if not nearby_stations:
            completed_at = self._clock_fn()
            return ZoneIngestionSummary(
                run_id=run_id,
                source=OpenAQClient.SOURCE_NAME,
                zone_id=zone.zone_id,
                zone_name=zone.name,
                started_at=started_at,
                completed_at=completed_at,
                duration_seconds=round(time.monotonic() - t0, 4),
                status=IngestionTaskStatus.PARTIAL_SUCCESS,
                limitations=[
                    (
                        f"No OpenAQ monitoring station found within "
                        f"{self.settings.openaq_coverage_radius_km:.1f} km of zone reference point."
                    )
                ],
            )

        records_fetched = 0
        records_written = 0
        duplicates_skipped = 0
        total_attempts = 0
        sensor_successes = 0
        sensor_failures = 0
        bronze_files: list[str] = []
        limitations: list[str] = []
        last_error: APIErrorInfo | None = None

        for station in nearby_stations:
            sensors, sensor_list_attempts, sensor_list_err = self._resolve_station_sensors(station)
            total_attempts += sensor_list_attempts
            if sensor_list_err is not None:
                sensor_failures += 1
                last_error = self._sanitize_error(sensor_list_err)
                limitations.append(
                    f"Failed to list sensors for station {station.location_id}: {last_error.message}"
                )
                continue
            if not sensors:
                limitations.append(f"Station {station.location_id} ({station.name}) has no sensors.")
                continue

            for sensor in sensors:
                watermark = self.bronze_storage.get_sensor_watermark(sensor.sensor_id)
                if watermark is not None:
                    datetime_from = watermark - timedelta(
                        minutes=self.settings.ingestion_overlap_minutes
                    )
                else:
                    datetime_from = now_utc - timedelta(hours=self.settings.ingestion_lookback_hours)
                datetime_to = now_utc

                result, attempts = execute_with_retry(
                    lambda s_id=sensor.sensor_id, st_id=station.location_id, d_from=datetime_from, d_to=datetime_to: (
                        self.openaq_client.get_sensor_measurements(
                            s_id,
                            d_from,
                            d_to,
                            zone=zone,
                            station_id=st_id,
                            limit=100,
                            max_pages=10,
                        )
                    ),
                    policy=self.retry_policy,
                    extract_error=lambda res: res.error,
                    sleep_fn=self._sleep_fn,
                    operation_name=f"openaq_sensor_{sensor.sensor_id}_{zone.zone_id}",
                )
                total_attempts += attempts

                if not result.is_success:
                    sensor_failures += 1
                    last_error = self._sanitize_error(result.error)
                    limitations.append(
                        f"Sensor {sensor.sensor_id} ({sensor.parameter_name}) fetch failed."
                    )
                    continue

                sensor_successes += 1
                records_fetched += len(result.records)
                hit_pagination_cap = len(result.records) >= 1000
                if hit_pagination_cap:
                    limitations.append(
                        f"Sensor {sensor.sensor_id} reached pagination cap (1000 records); "
                        "window may be truncated."
                    )

                new_records, new_keys, skipped = self.bronze_storage.filter_new_records(
                    result.records
                )
                duplicates_skipped += skipped

                if new_records:
                    ingestion_ts = self._clock_fn()
                    try:
                        written_path = self.bronze_storage.write_raw_batch(
                            run_id=run_id,
                            source=OpenAQClient.SOURCE_NAME,
                            zone_id=zone.zone_id,
                            zone_name=zone.name,
                            ingestion_timestamp=ingestion_ts,
                            data_classification=result.data_classification,
                            request_metadata={
                                "station_id": station.location_id,
                                "station_name": station.name,
                                "sensor_id": sensor.sensor_id,
                                "parameter": sensor.parameter_name,
                                "datetime_from": datetime_from.astimezone(timezone.utc).isoformat(),
                                "datetime_to": datetime_to.astimezone(timezone.utc).isoformat(),
                                "overlap_minutes": self.settings.ingestion_overlap_minutes,
                            },
                            raw_response=result.raw_response,
                            records=new_records,
                            records_written=len(new_records),
                            duplicates_skipped=skipped,
                            dedup_keys=new_keys,
                            suffix=f"s{sensor.sensor_id}",
                        )
                    except OSError as exc:
                        sensor_failures += 1
                        sensor_successes -= 1
                        last_error = APIErrorInfo(
                            error_type="storage_error",
                            message=f"Bronze write failed for sensor {sensor.sensor_id}: {type(exc).__name__}",
                        )
                        limitations.append(last_error.message)
                        continue

                    bronze_files.append(str(written_path))
                    records_written += len(new_records)

                    all_timestamps = [r.timestamp for r in result.records if r.timestamp is not None]
                    new_timestamps = [r.timestamp for r in new_records if r.timestamp is not None]
                    is_ascending = all(
                        t1 <= t2 for t1, t2 in zip(all_timestamps, all_timestamps[1:])
                    )
                    # Only advance watermark on truncated windows if records are ascending;
                    # otherwise hold watermark so unseen older records are not skipped.
                    if hit_pagination_cap and not is_ascending:
                        latest_ts = None
                        limitations.append(
                            f"Sensor {sensor.sensor_id} watermark held due to non-ascending truncated pagination."
                        )
                    else:
                        latest_ts = max(new_timestamps) if new_timestamps else None

                    self.bronze_storage.commit_sensor_progress(
                        sensor_id=sensor.sensor_id,
                        latest_timestamp=latest_ts,
                        new_dedup_keys=new_keys,
                    )

        if sensor_failures > 0 and sensor_successes == 0:
            status = IngestionTaskStatus.FAILED
        elif sensor_failures > 0 or (sensor_successes == 0 and limitations):
            status = IngestionTaskStatus.PARTIAL_SUCCESS
        else:
            status = IngestionTaskStatus.SUCCESS

        completed_at = self._clock_fn()
        return ZoneIngestionSummary(
            run_id=run_id,
            source=OpenAQClient.SOURCE_NAME,
            zone_id=zone.zone_id,
            zone_name=zone.name,
            started_at=started_at,
            completed_at=completed_at,
            duration_seconds=round(time.monotonic() - t0, 4),
            status=status,
            records_fetched=records_fetched,
            records_written=records_written,
            duplicates_skipped=duplicates_skipped,
            attempts=max(1, total_attempts),
            bronze_file=bronze_files[0] if bronze_files else None,
            error=last_error,
            limitations=limitations,
        )

    def ingest_openaq(
        self,
        *,
        zones: Sequence[Zone] | None = None,
        run_id: str | None = None,
    ) -> SourceIngestionSummary:
        """Run incremental OpenAQ ground-observation ingestion for target zones."""
        resolved_run_id = run_id or uuid.uuid4().hex
        target_zones = tuple(zones) if zones is not None else get_all_zones()
        started_at = self._clock_fn()
        t0 = time.monotonic()

        logger.info(
            "Starting OpenAQ ingestion (run_id=%s, zones=%d).",
            resolved_run_id,
            len(target_zones),
        )

        bbox = get_bengaluru_bbox(target_zones, padding_deg=0.25)
        discovery_result, discovery_attempts = execute_with_retry(
            lambda: self.openaq_client.find_locations(bbox=bbox, limit=100, max_pages=5),
            policy=self.retry_policy,
            extract_error=lambda res: res.error,
            sleep_fn=self._sleep_fn,
            operation_name="openaq_station_discovery",
        )

        if not discovery_result.is_success:
            sanitized_error = self._sanitize_error(discovery_result.error)
            completed_at = self._clock_fn()
            zone_summaries = [
                ZoneIngestionSummary(
                    run_id=resolved_run_id,
                    source=OpenAQClient.SOURCE_NAME,
                    zone_id=zone.zone_id,
                    zone_name=zone.name,
                    started_at=started_at,
                    completed_at=completed_at,
                    duration_seconds=0.0,
                    status=IngestionTaskStatus.FAILED,
                    attempts=discovery_attempts,
                    error=sanitized_error,
                    limitations=["OpenAQ station discovery unavailable."],
                )
                for zone in target_zones
            ]
            duration = round(time.monotonic() - t0, 4)
            logger.error(
                "OpenAQ ingestion failed during station discovery (run_id=%s, duration=%.3fs, error=%s).",
                resolved_run_id,
                duration,
                sanitized_error.message if sanitized_error else "unknown",
            )
            return SourceIngestionSummary(
                run_id=resolved_run_id,
                source=OpenAQClient.SOURCE_NAME,
                started_at=started_at,
                completed_at=completed_at,
                duration_seconds=duration,
                status=IngestionTaskStatus.FAILED,
                zones_failed=len(zone_summaries),
                zone_summaries=zone_summaries,
                error=sanitized_error,
                limitations=["OpenAQ station discovery could not complete."],
            )

        now_utc = self._clock_fn()
        zone_summaries = [
            self._ingest_openaq_zone(
                zone=zone,
                run_id=resolved_run_id,
                stations=discovery_result.locations,
                now_utc=now_utc,
            )
            for zone in target_zones
        ]

        completed_at = self._clock_fn()
        duration = round(time.monotonic() - t0, 4)
        status = _aggregate_source_status(zone_summaries)
        summary = SourceIngestionSummary(
            run_id=resolved_run_id,
            source=OpenAQClient.SOURCE_NAME,
            started_at=started_at,
            completed_at=completed_at,
            duration_seconds=duration,
            status=status,
            zones_succeeded=sum(1 for z in zone_summaries if z.status == IngestionTaskStatus.SUCCESS),
            zones_partial=sum(
                1 for z in zone_summaries if z.status == IngestionTaskStatus.PARTIAL_SUCCESS
            ),
            zones_failed=sum(1 for z in zone_summaries if z.status == IngestionTaskStatus.FAILED),
            total_records_fetched=sum(z.records_fetched for z in zone_summaries),
            total_records_written=sum(z.records_written for z in zone_summaries),
            total_duplicates_skipped=sum(z.duplicates_skipped for z in zone_summaries),
            zone_summaries=zone_summaries,
        )
        logger.info(
            "Completed OpenAQ ingestion (run_id=%s, status=%s, fetched=%d, written=%d, skipped=%d, duration=%.3fs).",
            resolved_run_id,
            summary.status.value,
            summary.total_records_fetched,
            summary.total_records_written,
            summary.total_duplicates_skipped,
            duration,
        )
        return summary

    def _ingest_forecast_source(
        self,
        *,
        source_name: str,
        fetch_zone_fn: Callable[[Zone], NormalizedFetchResult],
        zones: Sequence[Zone] | None = None,
        run_id: str | None = None,
    ) -> SourceIngestionSummary:
        """Shared ingestion routine for Open-Meteo weather and air-quality providers."""
        resolved_run_id = run_id or uuid.uuid4().hex
        target_zones = tuple(zones) if zones is not None else get_all_zones()
        started_at = self._clock_fn()
        t0 = time.monotonic()

        logger.info(
            "Starting %s ingestion (run_id=%s, zones=%d).",
            source_name,
            resolved_run_id,
            len(target_zones),
        )

        zone_summaries: list[ZoneIngestionSummary] = []
        for zone in target_zones:
            zone_started = self._clock_fn()
            z_t0 = time.monotonic()

            result, attempts = execute_with_retry(
                lambda z=zone: fetch_zone_fn(z),
                policy=self.retry_policy,
                extract_error=lambda res: res.error,
                sleep_fn=self._sleep_fn,
                operation_name=f"{source_name}_{zone.zone_id}",
            )

            if not result.is_success:
                sanitized_error = self._sanitize_error(result.error)
                zone_summaries.append(
                    ZoneIngestionSummary(
                        run_id=resolved_run_id,
                        source=source_name,
                        zone_id=zone.zone_id,
                        zone_name=zone.name,
                        started_at=zone_started,
                        completed_at=self._clock_fn(),
                        duration_seconds=round(time.monotonic() - z_t0, 4),
                        status=IngestionTaskStatus.FAILED,
                        attempts=attempts,
                        error=sanitized_error,
                    )
                )
                continue

            if result.status == FetchStatus.EMPTY:
                zone_summaries.append(
                    ZoneIngestionSummary(
                        run_id=resolved_run_id,
                        source=source_name,
                        zone_id=zone.zone_id,
                        zone_name=zone.name,
                        started_at=zone_started,
                        completed_at=self._clock_fn(),
                        duration_seconds=round(time.monotonic() - z_t0, 4),
                        status=IngestionTaskStatus.PARTIAL_SUCCESS,
                        attempts=attempts,
                        limitations=["Provider returned an empty hourly dataset."],
                    )
                )
                continue

            ingestion_ts = self._clock_fn()
            try:
                written_path = self.bronze_storage.write_raw_batch(
                    run_id=resolved_run_id,
                    source=source_name,
                    zone_id=zone.zone_id,
                    zone_name=zone.name,
                    ingestion_timestamp=ingestion_ts,
                    data_classification=result.data_classification,
                    request_metadata={
                        "latitude": zone.latitude,
                        "longitude": zone.longitude,
                        "timezone": zone.timezone,
                        **result.metadata,
                    },
                    raw_response=result.raw_response,
                    records=result.records,
                    records_written=len(result.records),
                )
            except OSError as exc:
                zone_summaries.append(
                    ZoneIngestionSummary(
                        run_id=resolved_run_id,
                        source=source_name,
                        zone_id=zone.zone_id,
                        zone_name=zone.name,
                        started_at=zone_started,
                        completed_at=self._clock_fn(),
                        duration_seconds=round(time.monotonic() - z_t0, 4),
                        status=IngestionTaskStatus.FAILED,
                        records_fetched=len(result.records),
                        records_written=0,
                        attempts=attempts,
                        error=APIErrorInfo(
                            error_type="storage_error",
                            message=f"Failed to write Bronze batch for {zone.zone_id}: {type(exc).__name__}",
                        ),
                    )
                )
                continue
            zone_summaries.append(
                ZoneIngestionSummary(
                    run_id=resolved_run_id,
                    source=source_name,
                    zone_id=zone.zone_id,
                    zone_name=zone.name,
                    started_at=zone_started,
                    completed_at=self._clock_fn(),
                    duration_seconds=round(time.monotonic() - z_t0, 4),
                    status=IngestionTaskStatus.SUCCESS,
                    records_fetched=len(result.records),
                    records_written=len(result.records),
                    attempts=attempts,
                    bronze_file=str(written_path),
                )
            )

        completed_at = self._clock_fn()
        duration = round(time.monotonic() - t0, 4)
        summary = SourceIngestionSummary(
            run_id=resolved_run_id,
            source=source_name,
            started_at=started_at,
            completed_at=completed_at,
            duration_seconds=duration,
            status=_aggregate_source_status(zone_summaries),
            zones_succeeded=sum(1 for z in zone_summaries if z.status == IngestionTaskStatus.SUCCESS),
            zones_partial=sum(
                1 for z in zone_summaries if z.status == IngestionTaskStatus.PARTIAL_SUCCESS
            ),
            zones_failed=sum(1 for z in zone_summaries if z.status == IngestionTaskStatus.FAILED),
            total_records_fetched=sum(z.records_fetched for z in zone_summaries),
            total_records_written=sum(z.records_written for z in zone_summaries),
            total_duplicates_skipped=sum(z.duplicates_skipped for z in zone_summaries),
            zone_summaries=zone_summaries,
        )
        logger.info(
            "Completed %s ingestion (run_id=%s, status=%s, fetched=%d, written=%d, duration=%.3fs).",
            source_name,
            resolved_run_id,
            summary.status.value,
            summary.total_records_fetched,
            summary.total_records_written,
            duration,
        )
        return summary

    def ingest_openmeteo_weather(
        self,
        *,
        zones: Sequence[Zone] | None = None,
        run_id: str | None = None,
        forecast_days: int = 1,
    ) -> SourceIngestionSummary:
        """Run Open-Meteo weather forecast ingestion for target zones."""
        return self._ingest_forecast_source(
            source_name=OpenMeteoWeatherClient.SOURCE_NAME,
            fetch_zone_fn=lambda zone: self.weather_client.fetch_zone_weather(
                zone,
                forecast_days=forecast_days,
            ),
            zones=zones,
            run_id=run_id,
        )

    def ingest_openmeteo_air_quality(
        self,
        *,
        zones: Sequence[Zone] | None = None,
        run_id: str | None = None,
        forecast_days: int = 1,
    ) -> SourceIngestionSummary:
        """Run Open-Meteo air-quality model forecast ingestion for target zones."""
        return self._ingest_forecast_source(
            source_name=OpenMeteoAirQualityClient.SOURCE_NAME,
            fetch_zone_fn=lambda zone: self.air_quality_client.fetch_zone_air_quality(
                zone,
                forecast_days=forecast_days,
            ),
            zones=zones,
            run_id=run_id,
        )

    def run_cycle(
        self,
        *,
        sources: Sequence[str] | None = None,
        zones: Sequence[Zone] | None = None,
    ) -> IngestionCycleSummary:
        """Execute one complete or filtered ingestion cycle across independent sources."""
        run_id = uuid.uuid4().hex
        started_at = self._clock_fn()
        t0 = time.monotonic()

        selected_sources = tuple(sources) if sources is not None else VALID_SOURCES
        unknown = [src for src in selected_sources if src not in VALID_SOURCES]
        if unknown:
            raise ValueError(f"Unsupported ingestion source(s): {', '.join(unknown)}")

        target_zones = tuple(zones) if zones is not None else get_all_zones()
        logger.info(
            "Starting ingestion cycle (run_id=%s, sources=%s, zones=%d).",
            run_id,
            ",".join(selected_sources),
            len(target_zones),
        )

        runners: dict[str, Callable[[], SourceIngestionSummary]] = {
            OpenAQClient.SOURCE_NAME: lambda: self.ingest_openaq(
                zones=target_zones,
                run_id=run_id,
            ),
            OpenMeteoWeatherClient.SOURCE_NAME: lambda: self.ingest_openmeteo_weather(
                zones=target_zones,
                run_id=run_id,
            ),
            OpenMeteoAirQualityClient.SOURCE_NAME: lambda: self.ingest_openmeteo_air_quality(
                zones=target_zones,
                run_id=run_id,
            ),
        }

        source_results: dict[str, SourceIngestionSummary] = {}
        for source_name in selected_sources:
            try:
                source_results[source_name] = runners[source_name]()
            except Exception as exc:  # Defensive isolation so other providers still run
                logger.exception(
                    "Unexpected failure in provider %s (run_id=%s): %s",
                    source_name,
                    run_id,
                    type(exc).__name__,
                )
                now = self._clock_fn()
                source_results[source_name] = SourceIngestionSummary(
                    run_id=run_id,
                    source=source_name,
                    started_at=now,
                    completed_at=now,
                    duration_seconds=0.0,
                    status=IngestionTaskStatus.FAILED,
                    error=APIErrorInfo(
                        error_type="unexpected_error",
                        message=f"Unexpected error in {source_name}: {type(exc).__name__}",
                    ),
                )

        completed_at = self._clock_fn()
        duration = round(time.monotonic() - t0, 4)
        cycle_status = _aggregate_cycle_status(list(source_results.values()))
        logger.info(
            "Completed ingestion cycle (run_id=%s, status=%s, duration=%.3fs).",
            run_id,
            cycle_status.value,
            duration,
        )
        return IngestionCycleSummary(
            run_id=run_id,
            started_at=started_at,
            completed_at=completed_at,
            duration_seconds=duration,
            status=cycle_status,
            sources=source_results,
        )
