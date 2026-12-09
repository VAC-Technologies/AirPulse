"""Automated tests for SQLAlchemy database connection, schema, Alembic, and constraints."""

from datetime import datetime, timezone
from pathlib import Path

from alembic import command
from alembic.config import Config
import pytest
from sqlalchemy import inspect, select
from sqlalchemy.exc import IntegrityError

from backend.app.database import (
    GoldHourlyAirQuality,
    SilverMeasurement,
    SilverRejectedRecord,
    create_db_engine,
    create_session_factory,
    init_db,
    normalize_database_url,
    session_scope,
)
from backend.app.database.repositories import upsert_silver_measurements


def test_database_url_normalization_for_postgres_and_sqlite() -> None:
    """Verify PostgreSQL URLs normalize to psycopg v3 while SQLite stays intact."""
    assert normalize_database_url("sqlite:///./airpulse.db") == "sqlite:///./airpulse.db"
    assert (
        normalize_database_url("postgresql://user:pass@localhost:5432/airpulse")
        == "postgresql+psycopg://user:pass@localhost:5432/airpulse"
    )
    assert (
        normalize_database_url("postgres://user:pass@localhost:5432/airpulse")
        == "postgresql+psycopg://user:pass@localhost:5432/airpulse"
    )


def test_alembic_migration_creates_all_medallion_tables(tmp_path: Path) -> None:
    """Verify Alembic `upgrade head` creates all 6 Medallion tables cleanly on SQLite."""
    db_path = tmp_path / "alembic_test.db"
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_path.as_posix()}")
    command.upgrade(cfg, "head")

    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    tables = set(inspect(engine).get_table_names())
    assert {
        "silver_measurements",
        "silver_rejected_records",
        "gold_hourly_air_quality",
        "gold_hourly_weather",
        "gold_zone_summaries",
        "medallion_runs",
    }.issubset(tables)
    engine.dispose()


def test_database_unique_constraints_and_forecast_revision_upsert(tmp_path: Path) -> None:
    """Verify unique constraints work and model_forecast upserts update only newer revisions."""
    db_url = f"sqlite:///{(tmp_path / 'constraints.db').as_posix()}"
    engine = create_db_engine(db_url)
    init_db(engine)
    session_factory = create_session_factory(engine)

    observed = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)
    t1 = datetime(2026, 12, 9, 10, 5, tzinfo=timezone.utc)
    t2 = datetime(2026, 12, 9, 10, 20, tzinfo=timezone.utc)

    base_row = {
        "record_key": "key-forecast-1",
        "source": "openmeteo_air_quality",
        "source_type": "model_forecast",
        "zone_id": "central_bengaluru",
        "zone_name": "Central Bengaluru",
        "latitude": 12.9716,
        "longitude": 77.5946,
        "station_id": None,
        "station_name": None,
        "sensor_id": None,
        "parameter": "pm2_5",
        "raw_parameter": "pm2_5",
        "value": 31.0,
        "unit": "ug/m3",
        "raw_unit": "µg/m³",
        "is_missing": False,
        "validation_status": "valid",
        "validation_notes": None,
        "observed_at_utc": observed,
        "original_timestamp": "2026-12-09T15:30",
        "ingestion_timestamp_utc": t1,
        "run_id": "run-1",
        "bronze_file": "bronze/file1.json",
    }

    with session_scope(session_factory) as session:
        ins, upd, skip = upsert_silver_measurements(session, [base_row])
        assert (ins, upd, skip) == (1, 0, 0)

        # Same timestamp -> skipped idempotently
        ins2, upd2, skip2 = upsert_silver_measurements(session, [base_row])
        assert (ins2, upd2, skip2) == (0, 0, 1)

        # Newer revised forecast -> updated in place
        revised = {**base_row, "value": 34.5, "ingestion_timestamp_utc": t2, "run_id": "run-2"}
        ins3, upd3, skip3 = upsert_silver_measurements(session, [revised])
        assert (ins3, upd3, skip3) == (0, 1, 0)

        stored = session.scalar(
            select(SilverMeasurement).where(SilverMeasurement.record_key == "key-forecast-1")
        )
        assert stored is not None
        assert stored.value == 34.5
        assert stored.run_id == "run-2"

        # Older revision arriving later must NOT overwrite newer forecast (34.5)
        older = {
            **base_row,
            "value": 19.0,
            "ingestion_timestamp_utc": datetime(2026, 12, 9, 10, 1, tzinfo=timezone.utc),
            "run_id": "run-old",
        }
        ins4, upd4, skip4 = upsert_silver_measurements(session, [older])
        assert (ins4, upd4, skip4) == (0, 0, 1)
        stored_after_old = session.scalar(
            select(SilverMeasurement).where(SilverMeasurement.record_key == "key-forecast-1")
        )
        assert stored_after_old is not None
        assert stored_after_old.value == 34.5

    # Verify session_scope rolls back cleanly on exception without partial commits
    with pytest.raises(RuntimeError):
        with session_scope(session_factory) as session:
            session.add(
                GoldHourlyAirQuality(
                    zone_id="rollback_zone",
                    zone_name="Rollback Zone",
                    hour_utc=observed,
                    parameter="pm2_5",
                    unit="ug/m3",
                    source="openaq",
                    source_type="ground_observation",
                    avg_value=10.0,
                    min_value=10.0,
                    max_value=10.0,
                    measurement_count=1,
                    missing_count=0,
                    expected_count=None,
                    completeness_ratio=None,
                    data_quality_flag="observed_cadence_unknown",
                )
            )
            raise RuntimeError("Force rollback")

    with session_scope(session_factory) as session:
        rolled_back = session.scalar(
            select(GoldHourlyAirQuality).where(GoldHourlyAirQuality.zone_id == "rollback_zone")
        )
        assert rolled_back is None

    # Direct duplicate Gold insert must raise IntegrityError on unique constraint
    with pytest.raises(IntegrityError):
        with session_scope(session_factory) as session:
            for idx in range(2):
                session.add(
                    GoldHourlyAirQuality(
                        zone_id="hebbal",
                        zone_name="Hebbal",
                        hour_utc=observed,
                        parameter="pm2_5",
                        unit="ug/m3",
                        source="openaq",
                        source_type="ground_observation",
                        avg_value=20.0 + idx,
                        min_value=20.0,
                        max_value=20.0,
                        measurement_count=1,
                        missing_count=0,
                        expected_count=1,
                        completeness_ratio=1.0,
                        data_quality_flag="complete",
                    )
                )

    # Direct duplicate rejected key must raise IntegrityError
    with pytest.raises(IntegrityError):
        with session_scope(session_factory) as session:
            for _ in range(2):
                session.add(
                    SilverRejectedRecord(
                        rejection_key="dup-rej-key",
                        source="openaq",
                        rejection_reason="bad",
                        raw_payload_json="{}",
                        bronze_file="f.json",
                    )
                )
    engine.dispose()
