"""End-to-end automated tests for the M3 Medallion pipeline and CLI."""

from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import func, select

from backend.app.database import (
    GoldHourlyAirQuality,
    GoldHourlyWeather,
    GoldZoneSummary,
    MedallionRun,
    SilverMeasurement,
    create_db_engine,
    create_session_factory,
    session_scope,
)
from backend.app.ingestion.bronze_storage import BronzeStorage
from backend.app.ingestion.schemas import DataClassification
from backend.app.medallion.pipeline import MedallionPipeline
from scripts.run_medallion import main as medallion_cli_main


def test_medallion_pipeline_end_to_end_forecast_revision_and_cli(tmp_path: Path) -> None:
    """Verify full Bronze -> Silver -> Gold execution, forecast revision upsert, and CLI."""
    bronze_dir = tmp_path / "bronze"
    storage = BronzeStorage(base_dir=bronze_dir)

    # First Open-Meteo weather run (temperature=24.0)
    storage.write_raw_batch(
        run_id="ingest-1",
        source="openmeteo_weather",
        zone_id="hebbal",
        zone_name="Hebbal",
        ingestion_timestamp=datetime(2026, 12, 9, 9, 0, tzinfo=timezone.utc),
        data_classification=DataClassification.MODEL_FORECAST,
        request_metadata={"latitude": 13.0358, "longitude": 77.597, "timezone": "Asia/Kolkata"},
        raw_response={
            "latitude": 13.04,
            "longitude": 77.6,
            "timezone": "Asia/Kolkata",
            "hourly_units": {"temperature_2m": "°C"},
            "hourly": {"time": ["2026-12-09T15:30"], "temperature_2m": [24.0]},
        },
        records=[],
    )

    # Revised Open-Meteo weather run for the same target hour (temperature=25.5)
    storage.write_raw_batch(
        run_id="ingest-2",
        source="openmeteo_weather",
        zone_id="hebbal",
        zone_name="Hebbal",
        ingestion_timestamp=datetime(2026, 12, 9, 9, 30, tzinfo=timezone.utc),
        data_classification=DataClassification.MODEL_FORECAST,
        request_metadata={"latitude": 13.0358, "longitude": 77.597, "timezone": "Asia/Kolkata"},
        raw_response={
            "latitude": 13.04,
            "longitude": 77.6,
            "timezone": "Asia/Kolkata",
            "hourly_units": {"temperature_2m": "°C"},
            "hourly": {"time": ["2026-12-09T15:30"], "temperature_2m": [25.5]},
        },
        records=[],
    )

    # OpenAQ ground observation
    storage.write_raw_batch(
        run_id="ingest-3",
        source="openaq",
        zone_id="hebbal",
        zone_name="Hebbal",
        ingestion_timestamp=datetime(2026, 12, 9, 9, 35, tzinfo=timezone.utc),
        data_classification=DataClassification.GROUND_OBSERVATION,
        request_metadata={"station_id": 101, "station_name": "Hebbal Monitor", "sensor_id": 201},
        raw_response={
            "meta": {"found": 1},
            "results": [
                {
                    "value": 38.0,
                    "parameter": {"id": 2, "name": "pm25", "units": "µg/m³"},
                    "period": {
                        "datetimeFrom": {"utc": "2026-12-09T09:00:00Z"},
                        "datetimeTo": {"utc": "2026-12-09T10:00:00Z"},
                    },
                }
            ],
        },
        records=[],
    )

    db_url = f"sqlite:///{(tmp_path / 'medallion.db').as_posix()}"
    engine = create_db_engine(db_url)
    pipeline = MedallionPipeline(engine=engine, bronze_dir=bronze_dir)

    exit_code = medallion_cli_main(["--init-db"], pipeline=pipeline)
    assert exit_code == 0

    session_factory = create_session_factory(engine)
    with session_scope(session_factory) as session:
        assert session.scalar(select(func.count()).select_from(SilverMeasurement)) == 2
        weather_silver = session.scalar(
            select(SilverMeasurement).where(SilverMeasurement.source == "openmeteo_weather")
        )
        assert weather_silver is not None
        assert weather_silver.value == 25.5  # Revised forecast applied cleanly
        assert session.scalar(select(func.count()).select_from(GoldHourlyWeather)) == 1
        assert session.scalar(select(func.count()).select_from(GoldHourlyAirQuality)) == 1
        assert session.scalar(select(func.count()).select_from(GoldZoneSummary)) == 2
        assert session.scalar(select(func.count()).select_from(MedallionRun)) == 1

    # Rerun via CLI with --source filter -> completely idempotent
    rerun_exit = medallion_cli_main(["--source", "openaq"], pipeline=pipeline)
    assert rerun_exit == 0

    with session_scope(session_factory) as session:
        assert session.scalar(select(func.count()).select_from(SilverMeasurement)) == 2
        assert session.scalar(select(func.count()).select_from(MedallionRun)) == 2
        gold_weather = session.scalar(select(GoldHourlyWeather))
        assert gold_weather is not None
        assert gold_weather.avg_value == 25.5

    # Verify a newer revised forecast arriving later refreshes Gold aggregates cleanly
    storage.write_raw_batch(
        run_id="ingest-4",
        source="openmeteo_weather",
        zone_id="hebbal",
        zone_name="Hebbal",
        ingestion_timestamp=datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc),
        data_classification=DataClassification.MODEL_FORECAST,
        request_metadata={"latitude": 13.0358, "longitude": 77.597, "timezone": "Asia/Kolkata"},
        raw_response={
            "latitude": 13.04,
            "longitude": 77.6,
            "timezone": "Asia/Kolkata",
            "hourly_units": {"temperature_2m": "°C"},
            "hourly": {"time": ["2026-12-09T15:30"], "temperature_2m": [27.0]},
        },
        records=[],
    )
    assert medallion_cli_main(["--source", "openmeteo_weather"], pipeline=pipeline) == 0
    with session_scope(session_factory) as session:
        assert session.scalar(select(func.count()).select_from(GoldHourlyWeather)) == 1
        refreshed_weather = session.scalar(select(GoldHourlyWeather))
        assert refreshed_weather is not None
        assert refreshed_weather.avg_value == 27.0

    # Verify malformed Bronze file is captured in summary and skip-stage options work
    bad_file = bronze_dir / "openmeteo_weather" / "2026" / "12" / "09" / "corrupt.json"
    bad_file.write_text("{broken json", encoding="utf-8")
    summary_with_err = pipeline.run(sources=["openmeteo_weather"], run_silver=True, run_gold=False)
    assert summary_with_err.status == "partial_success"
    assert summary_with_err.silver.files_failed == 1
    assert summary_with_err.gold.silver_rows_scanned == 0

    assert medallion_cli_main(["--skip-silver"], pipeline=pipeline) == 0
    engine.dispose()
