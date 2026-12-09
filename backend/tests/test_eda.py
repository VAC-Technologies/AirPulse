"""Automated tests for Milestone 4 Gold Exploratory Data Analysis and CLI."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from backend.app.analysis.eda import GoldEDAAnalyzer
from backend.app.database import (
    GoldHourlyAirQuality,
    GoldHourlyWeather,
    create_db_engine,
    create_session_factory,
    init_db,
    session_scope,
)
from scripts.run_eda import main as eda_cli_main


def _seed_eda_gold_db(db_path: Path):
    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    init_db(engine)
    session_factory = create_session_factory(engine)
    start = datetime(2026, 12, 4, 0, 0, tzinfo=timezone.utc)  # Includes weekday + weekend in IST

    aq_rows = []
    weather_rows = []
    for hour_offset in range(48):
        ts = start + timedelta(hours=hour_offset)
        for zone_id, base_pm in (("hebbal", 25.0), ("whitefield", 40.0)):
            # Ground observation PM2.5 (leave hour 10 missing_only for missingness test)
            is_miss = zone_id == "hebbal" and hour_offset == 10
            aq_rows.append(
                GoldHourlyAirQuality(
                    zone_id=zone_id,
                    zone_name=zone_id.title(),
                    hour_utc=ts,
                    parameter="pm2_5",
                    unit="ug/m3",
                    source="openaq",
                    source_type="ground_observation",
                    avg_value=None if is_miss else base_pm + (hour_offset % 6),
                    min_value=None if is_miss else base_pm,
                    max_value=None if is_miss else base_pm + 5.0,
                    measurement_count=0 if is_miss else 1,
                    missing_count=1 if is_miss else 0,
                    expected_count=None,
                    completeness_ratio=None,
                    data_quality_flag="missing_only" if is_miss else "observed_cadence_unknown",
                )
            )
            # Model forecast PM10
            aq_rows.append(
                GoldHourlyAirQuality(
                    zone_id=zone_id,
                    zone_name=zone_id.title(),
                    hour_utc=ts,
                    parameter="pm10",
                    unit="ug/m3",
                    source="openmeteo_air_quality",
                    source_type="model_forecast",
                    avg_value=base_pm * 1.6 + (hour_offset % 5),
                    min_value=base_pm * 1.6,
                    max_value=base_pm * 1.6 + 4.0,
                    measurement_count=1,
                    missing_count=0,
                    expected_count=1,
                    completeness_ratio=1.0,
                    data_quality_flag="complete",
                )
            )
            # Weather rows
            for w_param, w_unit, w_val in (
                ("temperature_2m", "degC", 22.0 + (hour_offset % 8)),
                ("relative_humidity_2m", "%", 70.0 - (hour_offset % 10)),
                ("wind_speed_10m", "km/h", 8.0 + (hour_offset % 4)),
            ):
                weather_rows.append(
                    GoldHourlyWeather(
                        zone_id=zone_id,
                        zone_name=zone_id.title(),
                        hour_utc=ts,
                        parameter=w_param,
                        unit=w_unit,
                        source="openmeteo_weather",
                        source_type="model_forecast",
                        avg_value=w_val,
                        min_value=w_val,
                        max_value=w_val,
                        measurement_count=1,
                        missing_count=0,
                        expected_count=1,
                        completeness_ratio=1.0,
                        data_quality_flag="complete",
                    )
                )

    with session_scope(session_factory) as session:
        session.add_all(aq_rows)
        session.add_all(weather_rows)

    return engine


def test_eda_handles_empty_database_without_fabricating_data(tmp_path: Path) -> None:
    """Verify EDA generates clean empty summary and zero plots when Gold tables are empty."""
    engine = create_db_engine(f"sqlite:///{(tmp_path / 'empty.db').as_posix()}")
    init_db(engine)

    analyzer = GoldEDAAnalyzer(engine=engine)
    out_dir = tmp_path / "eda_empty"
    report = analyzer.analyze(output_dir=out_dir)

    assert report.summary["has_data"] is False
    assert report.summary["gold_air_quality_rows"] == 0
    assert report.generated_plots == []
    assert report.report_json_path.exists()
    assert report.report_markdown_path.exists()
    engine.dispose()


def test_eda_generates_reports_plots_and_cli_runs_cleanly(tmp_path: Path) -> None:
    """Verify EDA computes separated distributions, correlations, missingness, and PNGs."""
    engine = _seed_eda_gold_db(tmp_path / "eda.db")
    analyzer = GoldEDAAnalyzer(engine=engine)
    out_dir = tmp_path / "eda_out"

    exit_code = eda_cli_main(["--output-dir", str(out_dir)], analyzer=analyzer)
    assert exit_code == 0

    summary_json = json.loads((out_dir / "eda_summary.json").read_text(encoding="utf-8"))
    assert summary_json["has_data"] is True
    assert summary_json["gold_air_quality_rows"] == 192
    assert summary_json["gold_weather_rows"] == 288

    # Ground observations and model forecasts remain clearly separated
    avail_types = {item["source_type"] for item in summary_json["data_availability_by_source"]}
    assert avail_types == {"ground_observation", "model_forecast"}

    # Missingness captures the missing_only hour
    hebbal_pm25_miss = [
        item
        for item in summary_json["missing_value_analysis"]
        if item["zone_id"] == "hebbal" and item["parameter"] == "pm2_5"
    ][0]
    assert hebbal_pm25_miss["missing_count"] == 1

    # Correlations computed against aligned weather pairs with weather provenance preserved
    assert len(summary_json["weather_pm25_correlations"]) == 3
    assert all(c["aligned_pairs"] > 0 for c in summary_json["weather_pm25_correlations"])
    assert all(c["weather_source"] == "openmeteo_weather" for c in summary_json["weather_pm25_correlations"])
    assert all(c["weather_source_type"] == "model_forecast" for c in summary_json["weather_pm25_correlations"])

    # Plots created on disk
    for expected_plot in (
        "pm25_pm10_distributions.png",
        "hourly_pm25_pattern.png",
        "weekday_vs_weekend_pm25.png",
        "zone_pm25_comparison.png",
        "weather_pollution_correlations.png",
        "missingness_and_coverage.png",
    ):
        plot_file = out_dir / expected_plot
        assert plot_file.exists()
        assert plot_file.stat().st_size > 0

    assert (out_dir / "eda_report.md").exists()
    engine.dispose()
