"""Automated tests for Bronze -> Silver validation, normalization, provenance, and idempotency."""

from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import func, select

from backend.app.database import (
    SilverMeasurement,
    SilverRejectedRecord,
    create_db_engine,
    create_session_factory,
    init_db,
    session_scope,
)
from backend.app.ingestion.bronze_storage import BronzeStorage
from backend.app.ingestion.schemas import DataClassification
from backend.app.medallion.bronze_reader import read_bronze_batches
from backend.app.medallion.silver_processor import SilverProcessor


def test_silver_normalizes_timestamps_units_preserves_provenance_and_rejects_invalid(
    tmp_path: Path,
) -> None:
    """Verify Silver normalizes IST/UTC timestamps & units, preserves nulls, and flags invalid data."""
    bronze_dir = tmp_path / "bronze"
    storage = BronzeStorage(base_dir=bronze_dir)

    # 1. OpenAQ Bronze envelope (valid, explicit missing, and invalid negative concentration)
    storage.write_raw_batch(
        run_id="run-openaq-1",
        source="openaq",
        zone_id="central_bengaluru",
        zone_name="Central Bengaluru",
        ingestion_timestamp=datetime(2026, 12, 9, 11, 0, tzinfo=timezone.utc),
        data_classification=DataClassification.GROUND_OBSERVATION,
        request_metadata={"station_id": 9901, "station_name": "Mock Central", "sensor_id": 5001},
        raw_response={
            "meta": {"found": 3},
            "results": [
                {
                    "value": 28.5,
                    "parameter": {"id": 2, "name": "pm25", "units": "µg/m³"},
                    "period": {
                        "datetimeFrom": {"utc": "2026-12-09T09:00:00Z"},
                        "datetimeTo": {"utc": "2026-12-09T10:00:00Z"},
                    },
                },
                {
                    "value": None,
                    "parameter": {"id": 2, "name": "pm25", "units": "µg/m³"},
                    "period": {
                        "datetimeFrom": {"utc": "2026-12-09T10:00:00Z"},
                        "datetimeTo": {"utc": "2026-12-09T11:00:00Z"},
                    },
                },
                {
                    "value": -12.0,  # physically impossible negative PM2.5 -> rejected
                    "parameter": {"id": 2, "name": "pm25", "units": "µg/m³"},
                    "period": {
                        "datetimeFrom": {"utc": "2026-12-09T11:00:00Z"},
                        "datetimeTo": {"utc": "2026-12-09T12:00:00Z"},
                    },
                },
            ],
        },
        records=[],
    )

    # 2. Open-Meteo AQ Bronze envelope (IST timestamp -> UTC conversion & model_forecast class)
    storage.write_raw_batch(
        run_id="run-om-aq-1",
        source="openmeteo_air_quality",
        zone_id="central_bengaluru",
        zone_name="Central Bengaluru",
        ingestion_timestamp=datetime(2026, 12, 9, 11, 5, tzinfo=timezone.utc),
        data_classification=DataClassification.MODEL_FORECAST,
        request_metadata={"latitude": 12.9716, "longitude": 77.5946, "timezone": "Asia/Kolkata"},
        raw_response={
            "latitude": 12.97,
            "longitude": 77.59,
            "timezone": "Asia/Kolkata",
            "hourly_units": {"pm2_5": "μg/m³", "european_aqi": "EAQI"},
            "hourly": {
                "time": ["2026-12-09T15:30"],  # 15:30 IST == 10:00 UTC
                "pm2_5": [36.2],
                "european_aqi": ["bad-string"],  # invalid non-numeric -> rejected
            },
        },
        records=[],
    )

    engine = create_db_engine(f"sqlite:///{(tmp_path / 'silver.db').as_posix()}")
    init_db(engine)
    session_factory = create_session_factory(engine)
    processor = SilverProcessor()

    read_result = read_bronze_batches(bronze_dir)
    with session_scope(session_factory) as session:
        summary1 = processor.process_bronze_result(session, read_result)

    assert summary1.files_succeeded == 2
    assert summary1.records_processed == 5
    assert summary1.records_inserted == 3  # 1 valid OpenAQ, 1 missing OpenAQ, 1 valid Open-Meteo
    assert summary1.records_rejected == 2  # -12.0 PM2.5 and "bad-string" EAQI
    assert summary1.rejected_skipped == 0

    with session_scope(session_factory) as session:
        rows = list(session.scalars(select(SilverMeasurement).order_by(SilverMeasurement.id)).all())
        assert len(rows) == 3

        obs = [r for r in rows if r.source == "openaq" and not r.is_missing][0]
        assert obs.source_type == "ground_observation"
        assert obs.parameter == "pm2_5"
        assert obs.raw_parameter == "pm25"
        assert obs.unit == "ug/m3"
        assert obs.raw_unit == "µg/m³"
        assert obs.station_id == "9901"
        assert obs.sensor_id == "5001"
        assert obs.observed_at_utc.replace(tzinfo=timezone.utc) == datetime(
            2026, 12, 9, 10, 0, tzinfo=timezone.utc
        )

        missing_obs = [r for r in rows if r.source == "openaq" and r.is_missing][0]
        assert missing_obs.value is None
        assert missing_obs.validation_status == "missing"

        model_row = [r for r in rows if r.source == "openmeteo_air_quality"][0]
        assert model_row.source_type == "model_forecast"
        assert model_row.unit == "ug/m3"
        assert model_row.original_timestamp == "2026-12-09T15:30"
        assert model_row.observed_at_utc.replace(tzinfo=timezone.utc) == datetime(
            2026, 12, 9, 10, 0, tzinfo=timezone.utc
        )

    # Reprocessing exact same Bronze files must be 100% idempotent (valid AND rejected)
    with session_scope(session_factory) as session:
        summary2 = processor.process_bronze_result(session, read_result)

    assert summary2.records_inserted == 0
    assert summary2.records_updated == 0
    assert summary2.records_skipped == 3
    assert summary2.records_rejected == 0
    assert summary2.rejected_skipped == 2

    with session_scope(session_factory) as session:
        assert session.scalar(select(func.count()).select_from(SilverMeasurement)) == 3
        assert session.scalar(select(func.count()).select_from(SilverRejectedRecord)) == 2
    engine.dispose()


def test_silver_distinct_sensor_keys_safe_unit_preservation_and_ground_correction(
    tmp_path: Path,
) -> None:
    """Verify sensor identity in natural keys, safe unit preservation, and ground corrections."""
    from backend.app.medallion.validation import normalize_unit

    # Ambiguous "ms" (milliseconds) must NOT be relabeled as "m/s"
    assert normalize_unit("ms") == "ms"
    assert normalize_unit("m/s") == "m/s"
    assert normalize_unit("mg/m³") == "mg/m3"

    bronze_dir = tmp_path / "bronze"
    storage = BronzeStorage(base_dir=bronze_dir)

    # Two distinct sensors at same zone & timestamp -> both must persist separately
    storage.write_raw_batch(
        run_id="run-s1",
        source="openaq",
        zone_id="hebbal",
        zone_name="Hebbal",
        ingestion_timestamp=datetime(2026, 12, 9, 10, 5, tzinfo=timezone.utc),
        data_classification=DataClassification.GROUND_OBSERVATION,
        request_metadata={"station_id": 10, "sensor_id": 1001},
        raw_response={
            "results": [
                {
                    "value": None,
                    "parameter": {"name": "pm25", "units": "µg/m³"},
                    "period": {"datetimeTo": {"utc": "2026-12-09T10:00:00Z"}},
                }
            ]
        },
        records=[],
    )
    storage.write_raw_batch(
        run_id="run-s2",
        source="openaq",
        zone_id="hebbal",
        zone_name="Hebbal",
        ingestion_timestamp=datetime(2026, 12, 9, 10, 5, tzinfo=timezone.utc),
        data_classification=DataClassification.GROUND_OBSERVATION,
        request_metadata={"station_id": 10, "sensor_id": 1002},
        raw_response={
            "results": [
                {
                    "value": 24.0,
                    "parameter": {"name": "pm25", "units": "µg/m³"},
                    "period": {"datetimeTo": {"utc": "2026-12-09T10:00:00Z"}},
                }
            ]
        },
        records=[],
    )

    engine = create_db_engine(f"sqlite:///{(tmp_path / 'sensors.db').as_posix()}")
    init_db(engine)
    session_factory = create_session_factory(engine)
    processor = SilverProcessor()

    # Batch 1 (initial two sensors at 10:05)
    with session_scope(session_factory) as session:
        summary1 = processor.process_bronze_result(session, read_bronze_batches(bronze_dir))
    assert summary1.records_inserted == 2
    assert summary1.records_updated == 0

    # Newer Bronze batch corrects sensor 1001's missing value -> 19.5
    storage.write_raw_batch(
        run_id="run-s1-corr",
        source="openaq",
        zone_id="hebbal",
        zone_name="Hebbal",
        ingestion_timestamp=datetime(2026, 12, 9, 10, 30, tzinfo=timezone.utc),
        data_classification=DataClassification.GROUND_OBSERVATION,
        request_metadata={"station_id": 10, "sensor_id": 1001},
        raw_response={
            "results": [
                {
                    "value": 19.5,
                    "parameter": {"name": "pm25", "units": "µg/m³"},
                    "period": {"datetimeTo": {"utc": "2026-12-09T10:00:00Z"}},
                }
            ]
        },
        records=[],
    )

    with session_scope(session_factory) as session:
        summary2 = processor.process_bronze_result(session, read_bronze_batches(bronze_dir))
    assert summary2.records_inserted == 0
    assert summary2.records_updated == 1
    assert summary2.records_skipped == 2

    # Older batch arriving later must NOT overwrite the newer 19.5 correction
    storage.write_raw_batch(
        run_id="run-s1-stale",
        source="openaq",
        zone_id="hebbal",
        zone_name="Hebbal",
        ingestion_timestamp=datetime(2026, 12, 9, 10, 1, tzinfo=timezone.utc),
        data_classification=DataClassification.GROUND_OBSERVATION,
        request_metadata={"station_id": 10, "sensor_id": 1001},
        raw_response={
            "results": [
                {
                    "value": 99.9,
                    "parameter": {"name": "pm25", "units": "µg/m³"},
                    "period": {"datetimeTo": {"utc": "2026-12-09T10:00:00Z"}},
                }
            ]
        },
        records=[],
    )

    with session_scope(session_factory) as session:
        summary3 = processor.process_bronze_result(session, read_bronze_batches(bronze_dir))
    assert summary3.records_inserted == 0
    assert summary3.records_updated == 0
    assert summary3.records_skipped == 4

    with session_scope(session_factory) as session:
        rows = list(session.scalars(select(SilverMeasurement).order_by(SilverMeasurement.sensor_id)).all())
        assert len(rows) == 2
        assert [r.sensor_id for r in rows] == ["1001", "1002"]
        assert rows[0].value == 19.5
        assert rows[0].is_missing is False
        assert rows[1].value == 24.0
    engine.dispose()
