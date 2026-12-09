"""Automated tests for Silver -> Gold aggregation and separation guarantees."""

from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select

from backend.app.database import (
    GoldHourlyAirQuality,
    GoldHourlyWeather,
    GoldZoneSummary,
    SilverMeasurement,
    create_db_engine,
    create_session_factory,
    init_db,
    session_scope,
)
from backend.app.medallion.gold_aggregator import GoldAggregator


def _silver_row(
    *,
    key: str,
    source: str,
    source_type: str,
    zone_id: str,
    parameter: str,
    unit: str,
    value: float | None,
    observed_at: datetime,
) -> SilverMeasurement:
    return SilverMeasurement(
        record_key=key,
        source=source,
        source_type=source_type,
        zone_id=zone_id,
        zone_name=zone_id.title(),
        parameter=parameter,
        raw_parameter=parameter,
        value=value,
        unit=unit,
        raw_unit=unit,
        is_missing=(value is None),
        validation_status="missing" if value is None else "valid",
        observed_at_utc=observed_at,
        original_timestamp=observed_at.isoformat(),
        ingestion_timestamp_utc=observed_at,
        run_id="test-run",
        bronze_file="test.json",
    )


def test_gold_aggregates_never_mix_sources_units_or_classifications_and_handle_missing(
    tmp_path: Path,
) -> None:
    """Verify Gold hourly AQ, weather, and zone summaries separate source_type and unit."""
    engine = create_db_engine(f"sqlite:///{(tmp_path / 'gold.db').as_posix()}")
    init_db(engine)
    session_factory = create_session_factory(engine)

    hour_10 = datetime(2026, 12, 9, 10, 15, tzinfo=timezone.utc)
    hour_10_b = datetime(2026, 12, 9, 10, 45, tzinfo=timezone.utc)
    hour_11 = datetime(2026, 12, 9, 11, 0, tzinfo=timezone.utc)

    with session_scope(session_factory) as session:
        session.add_all(
            [
                # Ground observation PM2.5 in ug/m3 (two readings in hour 10: 20 and 40 -> avg 30)
                _silver_row(
                    key="k1",
                    source="openaq",
                    source_type="ground_observation",
                    zone_id="hebbal",
                    parameter="pm2_5",
                    unit="ug/m3",
                    value=20.0,
                    observed_at=hour_10,
                ),
                _silver_row(
                    key="k2",
                    source="openaq",
                    source_type="ground_observation",
                    zone_id="hebbal",
                    parameter="pm2_5",
                    unit="ug/m3",
                    value=40.0,
                    observed_at=hour_10_b,
                ),
                # Ground observation PM2.5 in incompatible unit (mg/m3) -> must stay separate
                _silver_row(
                    key="k3",
                    source="openaq",
                    source_type="ground_observation",
                    zone_id="hebbal",
                    parameter="pm2_5",
                    unit="mg/m3",
                    value=0.05,
                    observed_at=hour_10,
                ),
                # Model forecast PM2.5 in ug/m3 -> must stay separate from ground observation
                _silver_row(
                    key="k4",
                    source="openmeteo_air_quality",
                    source_type="model_forecast",
                    zone_id="hebbal",
                    parameter="pm2_5",
                    unit="ug/m3",
                    value=50.0,
                    observed_at=hour_10,
                ),
                # Missing-only hour 11 -> avg/min/max must stay None (never fabricated)
                _silver_row(
                    key="k5",
                    source="openaq",
                    source_type="ground_observation",
                    zone_id="hebbal",
                    parameter="pm2_5",
                    unit="ug/m3",
                    value=None,
                    observed_at=hour_11,
                ),
                # Weather observation
                _silver_row(
                    key="k6",
                    source="openmeteo_weather",
                    source_type="model_forecast",
                    zone_id="hebbal",
                    parameter="temperature_2m",
                    unit="degC",
                    value=24.5,
                    observed_at=hour_10,
                ),
            ]
        )

    aggregator = GoldAggregator()
    with session_scope(session_factory) as session:
        g1 = aggregator.aggregate(session)
        # Re-running aggregation must be idempotent without duplicating rows
        g2 = aggregator.aggregate(session)

    assert g1.aq_rows_upserted == 4
    assert g1.weather_rows_upserted == 1
    assert g1.zone_summary_rows_upserted == 4
    assert g2.aq_rows_upserted == 4

    with session_scope(session_factory) as session:
        aq_rows = list(session.scalars(select(GoldHourlyAirQuality)).all())
        assert len(aq_rows) == 4

        ground_ug_h10 = [
            r
            for r in aq_rows
            if r.source_type == "ground_observation"
            and r.unit == "ug/m3"
            and r.hour_utc.replace(tzinfo=timezone.utc) == datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)
        ][0]
        assert ground_ug_h10.avg_value == 30.0
        assert ground_ug_h10.min_value == 20.0
        assert ground_ug_h10.max_value == 40.0
        assert ground_ug_h10.measurement_count == 2
        assert ground_ug_h10.expected_count is None
        assert ground_ug_h10.completeness_ratio is None
        assert ground_ug_h10.data_quality_flag == "observed_cadence_unknown"

        model_ug_h10 = [
            r
            for r in aq_rows
            if r.source_type == "model_forecast"
            and r.unit == "ug/m3"
            and r.hour_utc.replace(tzinfo=timezone.utc) == datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)
        ][0]
        assert model_ug_h10.avg_value == 50.0
        assert model_ug_h10.expected_count == 1
        assert model_ug_h10.completeness_ratio == 1.0
        assert model_ug_h10.data_quality_flag == "complete"

        ground_ug_h11 = [
            r
            for r in aq_rows
            if r.source_type == "ground_observation"
            and r.unit == "ug/m3"
            and r.hour_utc.replace(tzinfo=timezone.utc) == datetime(2026, 12, 9, 11, 0, tzinfo=timezone.utc)
        ][0]
        assert ground_ug_h11.avg_value is None
        assert ground_ug_h11.min_value is None
        assert ground_ug_h11.max_value is None
        assert ground_ug_h11.measurement_count == 0
        assert ground_ug_h11.missing_count == 1
        assert ground_ug_h11.data_quality_flag == "missing_only"

        weather_rows = list(session.scalars(select(GoldHourlyWeather)).all())
        assert len(weather_rows) == 1
        assert weather_rows[0].avg_value == 24.5
        assert weather_rows[0].expected_count == 1
        assert weather_rows[0].completeness_ratio == 1.0
        assert weather_rows[0].data_quality_flag == "complete"

        summaries = list(session.scalars(select(GoldZoneSummary)).all())
        assert len(summaries) == 4
        assert all(s.completeness_ratio is None for s in summaries)
    engine.dispose()
