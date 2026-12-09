"""Milestone 2 automated ingestion orchestrator for AirPulse."""

from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta, timezone
import logging
import threading
import time
import uuid

from backend.app.config import Settings, get_settings
from backend.app.config.zones import Zone, get_all_zones, get_bengaluru_bbox
from backend.app.ingestion.bronze_storage import (
    BronzeStorage,
    compute_forecast_payload_hash,
)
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
            max_seen_keys=self.settings.bronze_max_seen_keys,
            secrets_to_redact=secrets,
        )
        self.retry_policy = retry_policy or RetryPolicy(
            max_retries=self.settings.ingestion_max_retries,
            base_delay_seconds=self.settings.ingestion_retry_backoff_seconds,
            max_delay_seconds=self.settings.ingestion_max_retry_delay_seconds,
            jitter_ratio=self.settings.ingestion_retry_jitter_ratio,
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
            retry_after_seconds=error.retry_after_seconds,
        )

    def _resolve_station_sensors(
        self,
        station: OpenAQLocationInfo,
        *,
        stats_out: dict[str, int] | None = None,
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
            stats_out=stats_out,
        )
        return sensors_result.sensors, attempts, sensors_result.error

    def ingest_openaq(
        self,
        *,
        zones: Sequence[Zone] | None = None,
        run_id: str | None = None,
        stop_event: threading.Event | None = None,
    ) -> SourceIngestionSummary:
        """Run incremental OpenAQ ingestion with shared-sensor caching and safe watermarks."""
        resolved_run_id = run_id or uuid.uuid4().hex
        target_zones = tuple(zones) if zones is not None else get_all_zones()
        started_at = self._clock_fn()
        t0 = time.monotonic()

        logger.info(
            "Starting OpenAQ ingestion (run_id=%s, zones=%d).",
            resolved_run_id,
            len(target_zones),
        )

        http_stats: dict[str, int] = {
            "http_429_count": 0,
            "http_error_count": 0,
            "retry_count": 0,
        }

        with self.openaq_client.session():
            bbox = get_bengaluru_bbox(target_zones, padding_deg=0.25)
            discovery_result, discovery_attempts = execute_with_retry(
                lambda: self.openaq_client.find_locations(bbox=bbox, limit=100, max_pages=5),
                policy=self.retry_policy,
                extract_error=lambda res: res.error,
                sleep_fn=self._sleep_fn,
                operation_name="openaq_station_discovery",
                stats_out=http_stats,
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
                    http_429_count=http_stats["http_429_count"],
                    http_error_count=http_stats["http_error_count"],
                    retry_count=http_stats["retry_count"],
                    zone_summaries=zone_summaries,
                    error=sanitized_error,
                    limitations=["OpenAQ station discovery could not complete."],
                )

            now_utc = self._clock_fn()
            zone_accumulators: dict[str, dict[str, object]] = {
                zone.zone_id: {
                    "zone": zone,
                    "started_at": now_utc,
                    "records_fetched": 0,
                    "records_written": 0,
                    "duplicates_skipped": 0,
                    "total_attempts": 0,
                    "sensor_successes": 0,
                    "sensor_failures": 0,
                    "http_429_count": 0,
                    "http_error_count": 0,
                    "retry_count": 0,
                    "bronze_files": [],
                    "limitations": [],
                    "last_error": None,
                }
                for zone in target_zones
            }

            # Cache station sensor lists once per station across all matching zones.
            station_sensors_cache: dict[
                int, tuple[list[OpenAQSensorInfo], int, APIErrorInfo | None]
            ] = {}
            sensor_targets: dict[int, list[tuple[Zone, OpenAQLocationInfo, OpenAQSensorInfo]]] = (
                defaultdict(list)
            )
            sensor_meta_by_id: dict[int, OpenAQSensorInfo] = {}

            for zone in target_zones:
                acc = zone_accumulators[zone.zone_id]
                nearby_stations = [
                    station
                    for station in discovery_result.locations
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
                    acc["limitations"].append(  # type: ignore[union-attr]
                        f"No OpenAQ monitoring station found within "
                        f"{self.settings.openaq_coverage_radius_km:.1f} km of zone reference point."
                    )
                    continue

                for station in nearby_stations:
                    if station.location_id not in station_sensors_cache:
                        station_stats: dict[str, int] = {
                            "http_429_count": 0,
                            "http_error_count": 0,
                            "retry_count": 0,
                        }
                        sensors, attempts, err = self._resolve_station_sensors(
                            station,
                            stats_out=station_stats,
                        )
                        http_stats["http_429_count"] += station_stats["http_429_count"]
                        http_stats["http_error_count"] += station_stats["http_error_count"]
                        http_stats["retry_count"] += station_stats["retry_count"]
                        station_sensors_cache[station.location_id] = (sensors, attempts, err)
                    else:
                        sensors, attempts, err = station_sensors_cache[station.location_id]

                    acc["total_attempts"] += attempts  # type: ignore[operator]
                    if err is not None:
                        sanitized = self._sanitize_error(err)
                        acc["sensor_failures"] += 1  # type: ignore[operator]
                        acc["last_error"] = sanitized
                        acc["limitations"].append(  # type: ignore[union-attr]
                            f"Failed to list sensors for station {station.location_id}: {sanitized.message}"
                        )
                        continue
                    if not sensors:
                        acc["limitations"].append(  # type: ignore[union-attr]
                            f"Station {station.location_id} ({station.name}) has no sensors."
                        )
                        continue

                    for sensor in sensors:
                        sensor_meta_by_id.setdefault(sensor.sensor_id, sensor)
                        sensor_targets[sensor.sensor_id].append((zone, station, sensor))

            # Pre-compute shared query windows BEFORE fetching or updating watermarks.
            planned_windows: dict[int, tuple[datetime, datetime]] = {}
            for sensor_id, targets in sensor_targets.items():
                matching_zone_ids = [z.zone_id for z, _, _ in targets]
                shared_wm = self.bronze_storage.get_shared_sensor_watermark(
                    sensor_id,
                    matching_zone_ids,
                )
                if shared_wm is not None:
                    d_from = shared_wm - timedelta(
                        minutes=self.settings.ingestion_overlap_minutes
                    )
                else:
                    d_from = now_utc - timedelta(hours=self.settings.ingestion_lookback_hours)
                planned_windows[sensor_id] = (d_from, now_utc)

            unique_sensors_fetched = 0
            sensor_cache_hits = 0
            pace_seconds = max(0.0, float(self.settings.openaq_request_pace_seconds))
            interrupted = False

            for fetch_idx, (sensor_id, targets) in enumerate(sensor_targets.items()):
                if stop_event is not None and stop_event.is_set():
                    interrupted = True
                    logger.info(
                        "OpenAQ ingestion stopping gracefully before sensor %s due to shutdown signal.",
                        sensor_id,
                    )
                    break

                if fetch_idx > 0 and pace_seconds > 0.0:
                    self._sleep_fn(pace_seconds)

                datetime_from, datetime_to = planned_windows[sensor_id]
                primary_station = targets[0][1]
                sensor_stats: dict[str, int] = {
                    "http_429_count": 0,
                    "http_error_count": 0,
                    "retry_count": 0,
                }

                result, attempts = execute_with_retry(
                    lambda s_id=sensor_id, st_id=primary_station.location_id, d_from=datetime_from, d_to=datetime_to: (
                        self.openaq_client.get_sensor_measurements(
                            s_id,
                            d_from,
                            d_to,
                            zone=None,
                            station_id=st_id,
                            limit=100,
                            max_pages=10,
                        )
                    ),
                    policy=self.retry_policy,
                    extract_error=lambda res: res.error,
                    sleep_fn=self._sleep_fn,
                    operation_name=f"openaq_sensor_{sensor_id}",
                    stats_out=sensor_stats,
                )
                unique_sensors_fetched += 1
                sensor_cache_hits += max(0, len(targets) - 1)
                http_stats["http_429_count"] += sensor_stats["http_429_count"]
                http_stats["http_error_count"] += sensor_stats["http_error_count"]
                http_stats["retry_count"] += sensor_stats["retry_count"]

                if not result.is_success:
                    sanitized_err = self._sanitize_error(result.error)
                    sensor_info = sensor_meta_by_id[sensor_id]
                    for idx, (zone, _station, _sensor) in enumerate(targets):
                        acc = zone_accumulators[zone.zone_id]
                        acc["sensor_failures"] += 1  # type: ignore[operator]
                        if idx == 0:
                            acc["total_attempts"] += attempts  # type: ignore[operator]
                            acc["http_429_count"] += sensor_stats["http_429_count"]  # type: ignore[operator]
                            acc["http_error_count"] += sensor_stats["http_error_count"]  # type: ignore[operator]
                            acc["retry_count"] += sensor_stats["retry_count"]  # type: ignore[operator]
                        else:
                            acc["total_attempts"] += 1  # type: ignore[operator]
                        acc["last_error"] = sanitized_err
                        acc["limitations"].append(  # type: ignore[union-attr]
                            f"Sensor {sensor_id} ({sensor_info.parameter_name}) fetch failed."
                        )
                    continue

                hit_pagination_cap = len(result.records) >= 1000
                all_timestamps = [r.timestamp for r in result.records if r.timestamp is not None]
                is_ascending = all(
                    t1 <= t2 for t1, t2 in zip(all_timestamps, all_timestamps[1:])
                )

                succeeded_zone_ids: list[str] = []
                committed_keys: list[str] = []
                written_timestamps: list[datetime] = []

                for idx, (zone, station, sensor_info) in enumerate(targets):
                    acc = zone_accumulators[zone.zone_id]
                    if idx == 0:
                        acc["total_attempts"] += attempts  # type: ignore[operator]
                        acc["http_429_count"] += sensor_stats["http_429_count"]  # type: ignore[operator]
                        acc["http_error_count"] += sensor_stats["http_error_count"]  # type: ignore[operator]
                        acc["retry_count"] += sensor_stats["retry_count"]  # type: ignore[operator]
                    else:
                        acc["total_attempts"] += 1  # type: ignore[operator]

                    projected_records = [
                        rec.model_copy(
                            update={
                                "zone_id": zone.zone_id,
                                "zone_name": zone.name,
                                "station_id": station.location_id,
                            }
                        )
                        for rec in result.records
                    ]

                    acc["records_fetched"] += len(projected_records)  # type: ignore[operator]
                    if hit_pagination_cap:
                        acc["limitations"].append(  # type: ignore[union-attr]
                            f"Sensor {sensor_id} reached pagination cap (1000 records); "
                            "window may be truncated."
                        )

                    if projected_records:
                        new_records, new_keys, skipped = self.bronze_storage.filter_new_records(
                            projected_records
                        )
                    else:
                        new_records, new_keys, skipped = [], [], 0
                    acc["duplicates_skipped"] += skipped  # type: ignore[operator]

                    if new_records:
                        ingestion_ts = self._clock_fn()
                        try:
                            written_path = self.bronze_storage.write_raw_batch(
                                run_id=resolved_run_id,
                                source=OpenAQClient.SOURCE_NAME,
                                zone_id=zone.zone_id,
                                zone_name=zone.name,
                                ingestion_timestamp=ingestion_ts,
                                data_classification=result.data_classification,
                                request_metadata={
                                    "station_id": station.location_id,
                                    "station_name": station.name,
                                    "sensor_id": sensor_id,
                                    "parameter": sensor_info.parameter_name,
                                    "datetime_from": datetime_from.astimezone(timezone.utc).isoformat(),
                                    "datetime_to": datetime_to.astimezone(timezone.utc).isoformat(),
                                    "overlap_minutes": self.settings.ingestion_overlap_minutes,
                                    "shared_sensor_cached": idx > 0,
                                },
                                raw_response=result.raw_response,
                                records=new_records,
                                records_written=len(new_records),
                                duplicates_skipped=skipped,
                                dedup_keys=new_keys,
                                suffix=f"s{sensor_id}",
                            )
                        except OSError as exc:
                            acc["sensor_failures"] += 1  # type: ignore[operator]
                            write_err = APIErrorInfo(
                                error_type="storage_error",
                                message=f"Bronze write failed for sensor {sensor_id}: {type(exc).__name__}",
                            )
                            acc["last_error"] = write_err
                            acc["limitations"].append(write_err.message)  # type: ignore[union-attr]
                            continue

                        acc["bronze_files"].append(str(written_path))  # type: ignore[union-attr]
                        acc["records_written"] += len(new_records)  # type: ignore[operator]
                        committed_keys.extend(new_keys)
                        written_timestamps.extend(
                            r.timestamp for r in new_records if r.timestamp is not None
                        )

                    acc["sensor_successes"] += 1  # type: ignore[operator]
                    succeeded_zone_ids.append(zone.zone_id)

                all_zones_succeeded = len(succeeded_zone_ids) == len(targets)
                if hit_pagination_cap and not is_ascending:
                    latest_ts = None
                    for zone, _station, _sensor in targets:
                        zone_accumulators[zone.zone_id]["limitations"].append(  # type: ignore[union-attr]
                            f"Sensor {sensor_id} watermark held due to non-ascending truncated pagination."
                        )
                elif all_zones_succeeded and (written_timestamps or all_timestamps):
                    latest_ts = max(written_timestamps) if written_timestamps else max(all_timestamps)
                else:
                    latest_ts = None

                if committed_keys or (all_zones_succeeded and latest_ts is not None):
                    self.bronze_storage.commit_sensor_progress(
                        sensor_id=sensor_id,
                        latest_timestamp=latest_ts,
                        new_dedup_keys=committed_keys,
                        zone_ids=succeeded_zone_ids if all_zones_succeeded else None,
                        advance_global_watermark=all_zones_succeeded,
                    )

        completed_at = self._clock_fn()
        zone_summaries: list[ZoneIngestionSummary] = []
        for zone in target_zones:
            acc = zone_accumulators[zone.zone_id]
            s_ok = int(acc["sensor_successes"])  # type: ignore[arg-type]
            s_fail = int(acc["sensor_failures"])  # type: ignore[arg-type]
            lims: list[str] = list(dict.fromkeys(acc["limitations"]))  # type: ignore[arg-type]
            if interrupted:
                lims.append("OpenAQ cycle interrupted early due to shutdown signal.")
            if s_fail > 0 and s_ok == 0:
                z_status = IngestionTaskStatus.FAILED
            elif s_fail > 0 or (s_ok == 0 and lims):
                z_status = IngestionTaskStatus.PARTIAL_SUCCESS
            else:
                z_status = IngestionTaskStatus.SUCCESS
            b_files: list[str] = acc["bronze_files"]  # type: ignore[assignment]
            zone_summaries.append(
                ZoneIngestionSummary(
                    run_id=resolved_run_id,
                    source=OpenAQClient.SOURCE_NAME,
                    zone_id=zone.zone_id,
                    zone_name=zone.name,
                    started_at=started_at,
                    completed_at=completed_at,
                    duration_seconds=round(time.monotonic() - t0, 4),
                    status=z_status,
                    records_fetched=int(acc["records_fetched"]),  # type: ignore[arg-type]
                    records_written=int(acc["records_written"]),  # type: ignore[arg-type]
                    duplicates_skipped=int(acc["duplicates_skipped"]),  # type: ignore[arg-type]
                    attempts=max(1, int(acc["total_attempts"])),  # type: ignore[arg-type]
                    http_429_count=int(acc["http_429_count"]),  # type: ignore[arg-type]
                    http_error_count=int(acc["http_error_count"]),  # type: ignore[arg-type]
                    retry_count=int(acc["retry_count"]),  # type: ignore[arg-type]
                    bronze_file=b_files[0] if b_files else None,
                    error=acc["last_error"],  # type: ignore[arg-type]
                    limitations=lims,
                )
            )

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
            unique_sensors_fetched=unique_sensors_fetched,
            sensor_cache_hits=sensor_cache_hits,
            http_429_count=http_stats["http_429_count"],
            http_error_count=http_stats["http_error_count"],
            retry_count=http_stats["retry_count"],
            zone_summaries=zone_summaries,
        )
        logger.info(
            "Completed OpenAQ ingestion (run_id=%s, status=%s, unique_sensors=%d, cache_hits=%d, fetched=%d, written=%d, skipped=%d, http_429=%d, duration=%.3fs).",
            resolved_run_id,
            summary.status.value,
            unique_sensors_fetched,
            sensor_cache_hits,
            summary.total_records_fetched,
            summary.total_records_written,
            summary.total_duplicates_skipped,
            summary.http_429_count,
            duration,
        )
        return summary

    def _ingest_forecast_source(
        self,
        *,
        source_name: str,
        client_session_fn: Callable[[], object],
        fetch_zone_fn: Callable[[Zone], NormalizedFetchResult],
        zones: Sequence[Zone] | None = None,
        run_id: str | None = None,
        stop_event: threading.Event | None = None,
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
        with client_session_fn():  # type: ignore[attr-defined]
            for zone in target_zones:
                if stop_event is not None and stop_event.is_set():
                    logger.info(
                        "Stopping %s ingestion gracefully before zone %s due to shutdown signal.",
                        source_name,
                        zone.zone_id,
                    )
                    break

                zone_started = self._clock_fn()
                z_t0 = time.monotonic()
                zone_stats: dict[str, int] = {
                    "http_429_count": 0,
                    "http_error_count": 0,
                    "retry_count": 0,
                }

                result, attempts = execute_with_retry(
                    lambda z=zone: fetch_zone_fn(z),
                    policy=self.retry_policy,
                    extract_error=lambda res: res.error,
                    sleep_fn=self._sleep_fn,
                    operation_name=f"{source_name}_{zone.zone_id}",
                    stats_out=zone_stats,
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
                            http_429_count=zone_stats["http_429_count"],
                            http_error_count=zone_stats["http_error_count"],
                            retry_count=zone_stats["retry_count"],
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
                            http_429_count=zone_stats["http_429_count"],
                            http_error_count=zone_stats["http_error_count"],
                            retry_count=zone_stats["retry_count"],
                            limitations=["Provider returned an empty hourly dataset."],
                        )
                    )
                    continue

                payload_hash = compute_forecast_payload_hash(
                    source_name,
                    zone.zone_id,
                    result.raw_response,
                )
                if self.bronze_storage.is_unchanged_forecast_payload(
                    source=source_name,
                    zone_id=zone.zone_id,
                    payload_hash=payload_hash,
                ):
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
                            records_written=0,
                            duplicates_skipped=len(result.records),
                            attempts=attempts,
                            http_429_count=zone_stats["http_429_count"],
                            http_error_count=zone_stats["http_error_count"],
                            retry_count=zone_stats["retry_count"],
                            bronze_file=None,
                            limitations=[
                                "Open-Meteo payload hash unchanged since last persisted run; Bronze write skipped."
                            ],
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
                            "payload_hash": payload_hash,
                            **result.metadata,
                        },
                        raw_response=result.raw_response,
                        records=result.records,
                        records_written=len(result.records),
                    )
                    self.bronze_storage.record_forecast_payload_hash(
                        source=source_name,
                        zone_id=zone.zone_id,
                        payload_hash=payload_hash,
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
                            http_429_count=zone_stats["http_429_count"],
                            http_error_count=zone_stats["http_error_count"],
                            retry_count=zone_stats["retry_count"],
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
                        http_429_count=zone_stats["http_429_count"],
                        http_error_count=zone_stats["http_error_count"],
                        retry_count=zone_stats["retry_count"],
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
            http_429_count=sum(z.http_429_count for z in zone_summaries),
            http_error_count=sum(z.http_error_count for z in zone_summaries),
            retry_count=sum(z.retry_count for z in zone_summaries),
            zone_summaries=zone_summaries,
        )
        logger.info(
            "Completed %s ingestion (run_id=%s, status=%s, fetched=%d, written=%d, skipped=%d, duration=%.3fs).",
            source_name,
            resolved_run_id,
            summary.status.value,
            summary.total_records_fetched,
            summary.total_records_written,
            summary.total_duplicates_skipped,
            duration,
        )
        return summary

    def ingest_openmeteo_weather(
        self,
        *,
        zones: Sequence[Zone] | None = None,
        run_id: str | None = None,
        forecast_days: int = 1,
        stop_event: threading.Event | None = None,
    ) -> SourceIngestionSummary:
        """Run Open-Meteo weather forecast ingestion for target zones."""
        return self._ingest_forecast_source(
            source_name=OpenMeteoWeatherClient.SOURCE_NAME,
            client_session_fn=self.weather_client.session,
            fetch_zone_fn=lambda zone: self.weather_client.fetch_zone_weather(
                zone,
                forecast_days=forecast_days,
            ),
            zones=zones,
            run_id=run_id,
            stop_event=stop_event,
        )

    def ingest_openmeteo_air_quality(
        self,
        *,
        zones: Sequence[Zone] | None = None,
        run_id: str | None = None,
        forecast_days: int = 1,
        stop_event: threading.Event | None = None,
    ) -> SourceIngestionSummary:
        """Run Open-Meteo air-quality model forecast ingestion for target zones."""
        return self._ingest_forecast_source(
            source_name=OpenMeteoAirQualityClient.SOURCE_NAME,
            client_session_fn=self.air_quality_client.session,
            fetch_zone_fn=lambda zone: self.air_quality_client.fetch_zone_air_quality(
                zone,
                forecast_days=forecast_days,
            ),
            zones=zones,
            run_id=run_id,
            stop_event=stop_event,
        )

    def run_cycle(
        self,
        *,
        sources: Sequence[str] | None = None,
        zones: Sequence[Zone] | None = None,
        stop_event: threading.Event | None = None,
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
                stop_event=stop_event,
            ),
            OpenMeteoWeatherClient.SOURCE_NAME: lambda: self.ingest_openmeteo_weather(
                zones=target_zones,
                run_id=run_id,
                stop_event=stop_event,
            ),
            OpenMeteoAirQualityClient.SOURCE_NAME: lambda: self.ingest_openmeteo_air_quality(
                zones=target_zones,
                run_id=run_id,
                stop_event=stop_event,
            ),
        }

        source_results: dict[str, SourceIngestionSummary] = {}
        for source_name in selected_sources:
            if stop_event is not None and stop_event.is_set():
                logger.info("Stopping cycle before provider %s due to shutdown signal.", source_name)
                break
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
        cycle_summary = IngestionCycleSummary(
            run_id=run_id,
            started_at=started_at,
            completed_at=completed_at,
            duration_seconds=duration,
            status=cycle_status,
            sources=source_results,
        )
        try:
            self.bronze_storage.save_run_log(cycle_summary)
        except OSError as exc:
            logger.warning("Failed to persist ingestion run log for %s: %s", run_id, type(exc).__name__)
        return cycle_summary
