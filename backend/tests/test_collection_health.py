"""Automated tests for Workstream C read-only collection health monitoring report."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import pytest
from sqlalchemy import func, select

from backend.app.analysis.collection_health import generate_collection_health_report
from backend.app.config import Settings
from backend.app.database.connection import (
    create_db_engine,
    create_session_factory,
    session_scope,
)
from backend.app.database.models import (
    GoldHourlyAirQuality,
    GoldHourlyWeather,
    MedallionRun,
    SilverMeasurement,
    SilverRejectedRecord,
    init_db,
)
from backend.app.ingestion.bronze_storage import BronzeStorage
from backend.app.ingestion.schemas import (
    DataClassification,
    IngestionCycleSummary,
    IngestionTaskStatus,
    NormalizedRecord,
    SourceIngestionSummary,
)
from scripts.report_collection_health import main as health_cli_main


def _make_settings(tmp_path: Path, db_url: str) -> Settings:
    return Settings(
        app_name="AirPulse",
        app_env="test",
        database_url=db_url,
        bronze_data_dir=str(tmp_path / "bronze"),
        monitoring_output_dir=str(tmp_path / "monitoring"),
    )


def test_collection_health_empty_and_uninitialized_db(tmp_path: Path) -> None:
    """Report handles both uninitialized and empty DBs safely without zero-division errors."""
    # Case 1: uninitialized SQLite file (no tables created)
    uninit_url = f"sqlite:///{(tmp_path / 'uninit.db').as_posix()}"
    uninit_engine = create_db_engine(uninit_url)
    uninit_report = generate_collection_health_report(
        engine=uninit_engine,
        bronze_dir=tmp_path / "missing_bronze",
        output_dir=tmp_path / "out_uninit",
        settings=_make_settings(tmp_path, uninit_url),
    )
    assert uninit_report.summary["database_initialized"] is False
    assert uninit_report.summary["volume"]["silver"]["rows_total"] == 0
    assert uninit_report.summary["target_yield"]["weather_match_pct"] is None
    assert uninit_report.summary["reliability"]["run_logs_available"] is False
    assert uninit_report.summary["reliability"]["http_429_count"] is None
    uninit_engine.dispose()

    # Case 2: initialized empty DB
    empty_url = f"sqlite:///{(tmp_path / 'empty.db').as_posix()}"
    empty_engine = create_db_engine(empty_url)
    init_db(empty_engine)
    report = generate_collection_health_report(
        engine=empty_engine,
        bronze_dir=tmp_path / "bronze",
        output_dir=tmp_path / "out_empty",
        settings=_make_settings(tmp_path, empty_url),
    )
    assert report.summary["database_initialized"] is True
    assert report.summary["volume"]["bronze"]["files_total"] == 0
    assert report.summary["ground_pm25_coverage"]["zones_with_verified_coverage"] == 0
    assert len(report.summary["ground_pm25_coverage"]["zones_without_verified_coverage"]) == 10
    assert report.summary["reliability"]["duplicate_skip_ratio"] is None
    assert report.report_json_path is not None and report.report_json_path.exists()
    assert report.report_markdown_path is not None and report.report_markdown_path.exists()
    empty_engine.dispose()


def test_collection_health_partial_coverage_gaps_staleness_rejections_and_run_logs(
    tmp_path: Path,
) -> None:
    """Verify full metric breakdown, ground vs model separation, gaps, staleness, logs, and CLI."""
    bronze_dir = tmp_path / "bronze"
    storage = BronzeStorage(base_dir=bronze_dir)
    base_hr = datetime(2026, 12, 9, 0, 0, tzinfo=timezone.utc)

    # Write 1 OpenAQ Bronze file and 1 cycle run log with HTTP 429 & retry metrics
    rec = NormalizedRecord(
        source="openaq",
        zone_id="hebbal",
        zone_name="Hebbal",
        parameter="pm25",
        value=35.0,
        unit="µg/m³",
        timestamp=base_hr,
        retrieved_at=base_hr + timedelta(minutes=10),
        station_id=1001,
        sensor_id=5001,
        data_type=DataClassification.GROUND_OBSERVATION,
    )
    storage.write_raw_batch(
        run_id="r-log-1",
        source="openaq",
        zone_id="hebbal",
        zone_name="Hebbal",
        ingestion_timestamp=base_hr + timedelta(minutes=10),
        data_classification=DataClassification.GROUND_OBSERVATION,
        request_metadata={"station_id": 1001, "sensor_id": 5001},
        raw_response={"results": [{"value": 35.0}]},
        records=[rec],
    )
    storage.save_run_log(
        IngestionCycleSummary(
            run_id="r-log-1",
            started_at=base_hr,
            completed_at=base_hr + timedelta(minutes=1),
            duration_seconds=60.0,
            status=IngestionTaskStatus.PARTIAL_SUCCESS,
            sources={
                "openaq": SourceIngestionSummary(
                    run_id="r-log-1",
                    source="openaq",
                    started_at=base_hr,
                    completed_at=base_hr + timedelta(minutes=1),
                    duration_seconds=60.0,
                    status=IngestionTaskStatus.PARTIAL_SUCCESS,
                    http_429_count=7,
                    http_error_count=2,
                    retry_count=8,
                )
            },
        )
    )

    db_url = f"sqlite:///{(tmp_path / 'health.db').as_posix()}"
    engine = create_db_engine(db_url)
    init_db(engine)
    sf = create_session_factory(engine)

    with session_scope(sf) as session:
        # Ground PM2.5 for Hebbal at hours 00, 01, 04 (gap at 02, 03 -> 2h streak) and 05
        # Target at 00 -> 03 (missing), target at 01 -> 04 (valid!), giving 1 ground valid target
        ground_hours = [0, 1, 4, 5]
        for h in ground_hours:
            obs = base_hr + timedelta(hours=h)
            session.add(
                SilverMeasurement(
                    record_key=f"oaq-{h}",
                    source="openaq",
                    source_type="ground_observation",
                    zone_id="hebbal",
                    zone_name="Hebbal",
                    station_id="1001",
                    sensor_id="5001",
                    parameter="pm2_5",
                    raw_parameter="pm25",
                    value=30.0 + h,
                    unit="ug/m3",
                    raw_unit="µg/m³",
                    is_missing=False,
                    validation_status="valid",
                    observed_at_utc=obs,
                    original_timestamp=obs.isoformat(),
                    ingestion_timestamp_utc=base_hr + timedelta(hours=5, minutes=5),
                    run_id="r1",
                    bronze_file="b1.json",
                )
            )
            session.add(
                GoldHourlyAirQuality(
                    zone_id="hebbal",
                    zone_name="Hebbal",
                    hour_utc=obs,
                    parameter="pm2_5",
                    unit="ug/m3",
                    source="openaq",
                    source_type="ground_observation",
                    avg_value=30.0 + h,
                    min_value=30.0 + h,
                    max_value=30.0 + h,
                    measurement_count=1,
                    missing_count=0,
                    data_quality_flag="good",
                )
            )

        # Model AQ + weather for central_bengaluru across continuous hours 0..4 (0->3 and 1->4 targets)
        for h in range(5):
            obs = base_hr + timedelta(hours=h)
            session.add(
                SilverMeasurement(
                    record_key=f"omaq-{h}",
                    source="openmeteo_air_quality",
                    source_type="model_forecast",
                    zone_id="central_bengaluru",
                    zone_name="Central Bengaluru",
                    parameter="pm2_5",
                    raw_parameter="pm2_5",
                    value=40.0 + h,
                    unit="ug/m3",
                    raw_unit="µg/m³",
                    is_missing=False,
                    validation_status="valid",
                    observed_at_utc=obs,
                    original_timestamp=obs.isoformat(),
                    ingestion_timestamp_utc=base_hr + timedelta(hours=5, minutes=5),
                    run_id="r1",
                    bronze_file="b2.json",
                )
            )
            session.add(
                GoldHourlyAirQuality(
                    zone_id="central_bengaluru",
                    zone_name="Central Bengaluru",
                    hour_utc=obs,
                    parameter="pm2_5",
                    unit="ug/m3",
                    source="openmeteo_air_quality",
                    source_type="model_forecast",
                    avg_value=40.0 + h,
                    min_value=40.0 + h,
                    max_value=40.0 + h,
                    measurement_count=1,
                    missing_count=0,
                    expected_count=1,
                    completeness_ratio=1.0,
                    data_quality_flag="good",
                )
            )
            session.add(
                GoldHourlyWeather(
                    zone_id="central_bengaluru",
                    zone_name="Central Bengaluru",
                    hour_utc=obs,
                    parameter="temperature_2m",
                    unit="C",
                    source="openmeteo_weather",
                    source_type="model_forecast",
                    avg_value=25.0,
                    min_value=25.0,
                    max_value=25.0,
                    measurement_count=1,
                    missing_count=0,
                    expected_count=1,
                    completeness_ratio=1.0,
                    data_quality_flag="good",
                )
            )

        session.add(
            SilverRejectedRecord(
                rejection_key="rej-1",
                source="openaq",
                source_type="ground_observation",
                zone_id="hebbal",
                rejection_reason="negative_concentration",
                raw_payload_json="{}",
                bronze_file="b1.json",
            )
        )
        session.add(
            MedallionRun(
                run_id="med-1",
                started_at_utc=base_hr,
                completed_at_utc=base_hr + timedelta(seconds=2),
                duration_seconds=2.0,
                status="partial_success",
                silver_records_processed=10,
                silver_records_inserted=8,
                silver_records_updated=0,
                silver_records_skipped=1,
                silver_records_rejected=1,
            )
        )

    # Evaluate 10 hours later so observations are flagged stale (> 3h threshold)
    now_eval = base_hr + timedelta(hours=10)
    settings = _make_settings(tmp_path, db_url)
    report = generate_collection_health_report(
        engine=engine,
        bronze_dir=bronze_dir,
        output_dir=tmp_path / "monitoring",
        settings=settings,
        now_utc=now_eval,
        stale_threshold_seconds=10_800.0,
    )

    s = report.summary
    assert s["volume"]["bronze"]["files_total"] == 1
    assert s["volume"]["silver"]["rows_total"] == 9
    assert s["volume"]["silver"]["rejected_rows"] == 1
    assert s["volume"]["silver"]["by_source_type"] == {"ground_observation": 4, "model_forecast": 5}

    ground_cov = s["ground_pm25_coverage"]
    assert ground_cov["zones_with_verified_coverage"] == 1
    assert ground_cov["zones_with_valid_3h_targets"] == 1
    assert ground_cov["zones_with_valid_3h_targets_ids"] == ["hebbal"]
    assert "whitefield" in ground_cov["zones_without_verified_coverage"]
    hebbal_ground = ground_cov["by_zone"]["hebbal"]
    assert hebbal_ground["distinct_observation_hours"] == 4
    assert hebbal_ground["ground_valid_3h_targets"] == 1
    assert hebbal_ground["has_valid_3h_targets"] is True
    assert hebbal_ground["missing_hours"] == 2
    assert hebbal_ground["longest_missing_streak_hours"] == 2
    assert hebbal_ground["station_ids"] == ["1001"]
    assert hebbal_ground["sensor_ids"] == ["5001"]

    model_cov = s["model_forecast_coverage"]["by_zone"]["central_bengaluru"]
    assert model_cov["openmeteo_pm25_distinct_hours"] == 5
    assert model_cov["weather_join_match_pct"] == 100.0

    assert s["freshness"]["is_stale_observation"] is True
    assert s["reliability"]["run_logs_available"] is True
    assert s["reliability"]["http_429_count"] == 7
    assert s["reliability"]["http_error_count"] == 2
    assert s["reliability"]["retry_count"] == 8
    assert s["reliability"]["rejection_reasons"] == {"negative_concentration": 1}
    assert s["reliability"]["duplicate_skip_ratio"] == 0.1

    ty = s["target_yield"]
    assert ty["ground_observation_rows"] == 4
    assert ty["ground_observation_valid_targets"] == 1  # hour 01 -> hour 04
    assert ty["model_forecast_rows"] == 5
    assert ty["model_forecast_valid_targets"] == 2  # hours 0->3 and 1->4

    # Verify JSON and Markdown outputs match structure and clarity labels
    parsed_json = json.loads(report.report_json_path.read_text(encoding="utf-8"))
    assert parsed_json["reliability"]["http_429_count"] == 7
    md_text = report.report_markdown_path.read_text(encoding="utf-8")
    assert "AirPulse Collection Health Report" in md_text
    assert "Zones with at least one ground-observation PM2.5 hour" in md_text
    assert "Zones with at least one valid 3-hour ground target" in md_text
    assert "OpenAQ Only" in md_text

    # Run via CLI entrypoint too and confirm read-only behavior
    cli_exit = health_cli_main(
        ["--bronze-dir", str(bronze_dir), "--output-dir", str(tmp_path / "cli_out")],
        engine=engine,
        settings=settings,
    )
    assert cli_exit == 0
    with session_scope(sf) as session:
        assert session.scalar(select(func.count()).select_from(SilverMeasurement)) == 9

    engine.dispose()


def test_single_observation_zone_not_classified_as_forecast_ready_and_strict_read_only(
    tmp_path: Path,
) -> None:
    """Zone with 1 ground hour is NOT forecast-ready, and save_outputs=False writes nothing."""
    bronze_dir = tmp_path / "bronze"
    monitoring_dir = tmp_path / "monitoring"
    features_dir = tmp_path / "features"
    monitoring_dir.mkdir(parents=True, exist_ok=True)
    features_dir.mkdir(parents=True, exist_ok=True)

    storage = BronzeStorage(base_dir=bronze_dir)
    obs = datetime(2026, 12, 9, 6, 0, tzinfo=timezone.utc)
    rec = NormalizedRecord(
        source="openaq",
        zone_id="peenya",
        zone_name="Peenya",
        parameter="pm25",
        value=29.0,
        unit="µg/m³",
        timestamp=obs,
        retrieved_at=obs + timedelta(minutes=5),
        station_id=2001,
        sensor_id=6001,
        data_type=DataClassification.GROUND_OBSERVATION,
    )
    bronze_file = storage.write_raw_batch(
        run_id="ro-1",
        source="openaq",
        zone_id="peenya",
        zone_name="Peenya",
        ingestion_timestamp=obs + timedelta(minutes=5),
        data_classification=DataClassification.GROUND_OBSERVATION,
        request_metadata={"station_id": 2001, "sensor_id": 6001},
        raw_response={"results": [{"value": 29.0}]},
        records=[rec],
    )
    storage.commit_sensor_progress(sensor_id=6001, latest_timestamp=obs, new_dedup_keys=["k1"], zone_ids=["peenya"])

    sentinel_feature = features_dir / "pm25_3h_features.csv"
    sentinel_feature.write_text("existing_sentinel\n", encoding="utf-8")

    db_url = f"sqlite:///{(tmp_path / 'ro.db').as_posix()}"
    engine = create_db_engine(db_url)
    init_db(engine)
    sf = create_session_factory(engine)
    with session_scope(sf) as session:
        session.add(
            SilverMeasurement(
                record_key="ro-silver-1",
                source="openaq",
                source_type="ground_observation",
                zone_id="peenya",
                zone_name="Peenya",
                station_id="2001",
                sensor_id="6001",
                parameter="pm2_5",
                raw_parameter="pm25",
                value=29.0,
                unit="ug/m3",
                raw_unit="µg/m³",
                is_missing=False,
                validation_status="valid",
                observed_at_utc=obs,
                original_timestamp=obs.isoformat(),
                ingestion_timestamp_utc=obs + timedelta(minutes=5),
                run_id="ro-1",
                bronze_file=str(bronze_file),
            )
        )
        session.add(
            GoldHourlyAirQuality(
                zone_id="peenya",
                zone_name="Peenya",
                hour_utc=obs,
                parameter="pm2_5",
                unit="ug/m3",
                source="openaq",
                source_type="ground_observation",
                avg_value=29.0,
                min_value=29.0,
                max_value=29.0,
                measurement_count=1,
                missing_count=0,
                data_quality_flag="good",
            )
        )

    def _snapshot_tree(root: Path) -> dict[str, bytes]:
        return {
            str(p.relative_to(root)): p.read_bytes()
            for p in sorted(root.rglob("*"))
            if p.is_file()
        }

    before_tree = _snapshot_tree(tmp_path)
    settings = Settings(
        app_name="AirPulse",
        app_env="test",
        database_url=db_url,
        bronze_data_dir=str(bronze_dir),
        monitoring_output_dir=str(monitoring_dir),
        features_output_dir=str(features_dir),
    )

    ro_report = generate_collection_health_report(
        engine=engine,
        bronze_dir=bronze_dir,
        output_dir=monitoring_dir,
        settings=settings,
        now_utc=obs + timedelta(hours=1),
        save_outputs=False,
    )

    # Assertion A: 1 observation counts in >=1h ground metric, NOT in 3h forecast-target readiness
    assert ro_report.summary["ground_pm25_coverage"]["zones_with_verified_coverage"] == 1
    assert ro_report.summary["ground_pm25_coverage"]["zones_with_valid_3h_targets"] == 0
    assert ro_report.summary["ground_pm25_coverage"]["by_zone"]["peenya"]["has_verified_pm25_coverage"] is True
    assert ro_report.summary["ground_pm25_coverage"]["by_zone"]["peenya"]["ground_valid_3h_targets"] == 0
    assert ro_report.summary["ground_pm25_coverage"]["by_zone"]["peenya"]["has_valid_3h_targets"] is False

    # Assertion B: save_outputs=False writes zero report, Bronze, state, run log, or feature files
    assert ro_report.report_json_path is None
    assert ro_report.report_markdown_path is None
    assert list(monitoring_dir.iterdir()) == []
    assert sentinel_feature.read_text(encoding="utf-8") == "existing_sentinel\n"
    after_tree = _snapshot_tree(tmp_path)
    # Exclude SQLite WAL/SHM transient file handles if any, check non-db files & Silver/Gold row counts strictly
    before_non_db = {k: v for k, v in before_tree.items() if not k.startswith("ro.db")}
    after_non_db = {k: v for k, v in after_tree.items() if not k.startswith("ro.db")}
    assert before_non_db == after_non_db

    with session_scope(sf) as session:
        assert session.scalar(select(func.count()).select_from(SilverMeasurement)) == 1
        assert session.scalar(select(func.count()).select_from(GoldHourlyAirQuality)) == 1

    engine.dispose()
