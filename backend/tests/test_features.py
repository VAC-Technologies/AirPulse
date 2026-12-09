"""Automated tests for Milestone 4 leakage-free PM2.5 feature engineering."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from backend.app.database import (
    GoldHourlyAirQuality,
    GoldHourlyWeather,
    create_db_engine,
    create_session_factory,
    init_db,
    session_scope,
)
from backend.app.features.pipeline import (
    AmbiguousWeatherSourceError,
    FeatureEngineeringPipeline,
    build_features_from_frames,
)
from scripts.build_features import main as build_features_cli_main


def _aq_df_row(
    *,
    zone_id: str,
    hour_utc: datetime,
    avg_value: float | None,
    source: str = "openmeteo_air_quality",
    source_type: str = "model_forecast",
    unit: str = "ug/m3",
) -> dict:
    return {
        "zone_id": zone_id,
        "zone_name": zone_id.title(),
        "hour_utc": hour_utc,
        "parameter": "pm2_5",
        "unit": unit,
        "source": source,
        "source_type": source_type,
        "avg_value": avg_value,
    }


def test_feature_lags_rolling_target_alignment_and_zero_leakage() -> None:
    """Verify exact 3h target alignment, lags, rolling means, and zero future leakage."""
    t0 = datetime(2026, 12, 9, 0, 0, tzinfo=timezone.utc)
    # 16 consecutive hours: value = 10 + hour_index
    aq_rows = [
        _aq_df_row(zone_id="hebbal", hour_utc=t0 + timedelta(hours=h), avg_value=float(10 + h))
        for h in range(16)
    ]
    aq_df = pd.DataFrame(aq_rows)

    weather_rows = [
        {
            "zone_id": "hebbal",
            "hour_utc": t0 + timedelta(hours=h),
            "parameter": "temperature_2m",
            "unit": "degC",
            "source": "openmeteo_weather",
            "source_type": "model_forecast",
            "avg_value": 20.0 + h,
        }
        for h in range(16)
    ]
    weather_df = pd.DataFrame(weather_rows)

    features = build_features_from_frames(aq_df, weather_df)
    assert len(features) == 16

    # Inspect row at h=10 (10:00 UTC == 15:30 IST)
    row_10 = features[features["timestamp_utc"] == t0 + timedelta(hours=10)].iloc[0]
    assert row_10["pm2_5_current"] == 20.0
    assert row_10["pm2_5_lag_1h"] == 19.0
    assert row_10["pm2_5_lag_2h"] == 18.0
    assert row_10["pm2_5_lag_3h"] == 17.0
    assert row_10["pm2_5_lag_6h"] == 14.0
    assert pd.isna(row_10["pm2_5_lag_12h"])  # 10 - 12 = -2 -> unavailable!
    assert row_10["pm2_5_rolling_mean_3h"] == pytest.approx((18.0 + 19.0 + 20.0) / 3.0)
    assert row_10["pm2_5_rolling_mean_6h"] == pytest.approx(sum(range(15, 21)) / 6.0)
    assert row_10["temperature_2m"] == 30.0
    assert row_10["target_pm2_5_3h"] == 23.0  # h=13 value
    assert row_10["hour"] == 15  # 10:00 UTC in Asia/Kolkata

    # Leakage test: mutate ONLY h=13 (future relative to h=10) and ensure h=10 inputs stay identical
    mutated_aq = aq_df.copy()
    mutated_aq.loc[mutated_aq["hour_utc"] == t0 + timedelta(hours=13), "avg_value"] = 999.0
    mutated_features = build_features_from_frames(mutated_aq, weather_df)
    mutated_row_10 = mutated_features[
        mutated_features["timestamp_utc"] == t0 + timedelta(hours=10)
    ].iloc[0]

    assert mutated_row_10["target_pm2_5_3h"] == 999.0
    for col in (
        "pm2_5_current",
        "pm2_5_lag_1h",
        "pm2_5_lag_2h",
        "pm2_5_lag_3h",
        "pm2_5_lag_6h",
        "pm2_5_rolling_mean_3h",
        "pm2_5_rolling_mean_6h",
        "pm2_5_rolling_mean_12h",
        "temperature_2m",
    ):
        assert mutated_row_10[col] == row_10[col]

    # Unavailable weather columns (e.g. precipitation) must not be fabricated
    assert "precipitation" not in features.columns


def test_zone_and_source_isolation_and_duplicate_timestamps() -> None:
    """Verify zones and source classifications never leak into each other and duplicates resolve."""
    t0 = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)
    aq_df = pd.DataFrame(
        [
            _aq_df_row(zone_id="hebbal", hour_utc=t0, avg_value=10.0),
            # Duplicate timestamp for hebbal -> last wins deterministically
            _aq_df_row(zone_id="hebbal", hour_utc=t0, avg_value=12.0),
            _aq_df_row(zone_id="hebbal", hour_utc=t0 + timedelta(hours=1), avg_value=14.0),
            # Different zone at same hours must never mix
            _aq_df_row(zone_id="peenya", hour_utc=t0, avg_value=80.0),
            _aq_df_row(zone_id="peenya", hour_utc=t0 + timedelta(hours=1), avg_value=84.0),
            # Different source_type at hebbal must never mix
            _aq_df_row(
                zone_id="hebbal",
                hour_utc=t0 + timedelta(hours=1),
                avg_value=50.0,
                source="openaq",
                source_type="ground_observation",
            ),
        ]
    )

    features = build_features_from_frames(aq_df)
    assert len(features) == 5

    peenya_t1 = features[
        (features["zone_id"] == "peenya") & (features["timestamp_utc"] == t0 + timedelta(hours=1))
    ].iloc[0]
    assert peenya_t1["pm2_5_lag_1h"] == 80.0

    hebbal_model_t1 = features[
        (features["zone_id"] == "hebbal")
        & (features["aq_source_type"] == "model_forecast")
        & (features["timestamp_utc"] == t0 + timedelta(hours=1))
    ].iloc[0]
    assert hebbal_model_t1["pm2_5_lag_1h"] == 12.0

    hebbal_ground_t1 = features[
        (features["zone_id"] == "hebbal")
        & (features["aq_source_type"] == "ground_observation")
        & (features["timestamp_utc"] == t0 + timedelta(hours=1))
    ].iloc[0]
    assert pd.isna(hebbal_ground_t1["pm2_5_lag_1h"])  # Ground series has no t0 row!


def test_irregular_intervals_missing_hours_and_missing_pm25_values() -> None:
    """Verify missing hours and null PM2.5 values are never interpolated or mis-shifted."""
    t0 = datetime(2026, 12, 9, 8, 0, tzinfo=timezone.utc)
    # Irregular timestamps: 08:00, 10:00 (09:00 missing!), 11:00 (value=None), 13:00 (12:00 missing!)
    aq_df = pd.DataFrame(
        [
            _aq_df_row(zone_id="whitefield", hour_utc=t0, avg_value=20.0),
            _aq_df_row(zone_id="whitefield", hour_utc=t0 + timedelta(hours=2), avg_value=30.0),
            _aq_df_row(zone_id="whitefield", hour_utc=t0 + timedelta(hours=3), avg_value=None),
            _aq_df_row(zone_id="whitefield", hour_utc=t0 + timedelta(hours=5), avg_value=45.0),
        ]
    )

    features = build_features_from_frames(aq_df)
    # Only the 4 actual timestamps appear (no fabricated 09:00 or 12:00 rows)
    assert len(features) == 4

    row_08 = features[features["timestamp_utc"] == t0].iloc[0]
    # 08:00 + 3h = 11:00, whose avg_value is None -> target must be NaN (not 45.0!)
    assert pd.isna(row_08["target_pm2_5_3h"])

    row_10 = features[features["timestamp_utc"] == t0 + timedelta(hours=2)].iloc[0]
    # 10:00 - 1h = 09:00 (missing hour) -> lag_1h is NaN, lag_2h is 08:00 (20.0), target +3h is 13:00 (45.0)
    assert pd.isna(row_10["pm2_5_lag_1h"])
    assert row_10["pm2_5_lag_2h"] == 20.0
    assert row_10["target_pm2_5_3h"] == 45.0

    row_11 = features[features["timestamp_utc"] == t0 + timedelta(hours=3)].iloc[0]
    assert pd.isna(row_11["pm2_5_current"])

    # With drop_missing_target=True, only 10:00 has a valid +3h target (45.0)
    supervised = build_features_from_frames(aq_df, drop_missing_target=True)
    assert len(supervised) == 1
    assert supervised.iloc[0]["timestamp_utc"] == t0 + timedelta(hours=2)


def test_feature_pipeline_empty_db_reproducibility_and_cli(tmp_path: Path) -> None:
    """Verify empty DB handling, deterministic repeated CSV output, and CLI flags."""
    db_url = f"sqlite:///{(tmp_path / 'features.db').as_posix()}"
    engine = create_db_engine(db_url)
    init_db(engine)
    session_factory = create_session_factory(engine)

    pipeline = FeatureEngineeringPipeline(engine=engine)
    empty_out = tmp_path / "empty_features"
    empty_res = pipeline.build(output_dir=empty_out)
    assert empty_res.dataframe.empty
    assert empty_res.output_csv_path is not None and empty_res.output_csv_path.exists()

    # Seed synthetic Gold data
    t0 = datetime(2026, 12, 9, 0, 0, tzinfo=timezone.utc)
    with session_scope(session_factory) as session:
        for h in range(6):
            ts = t0 + timedelta(hours=h)
            session.add(
                GoldHourlyAirQuality(
                    zone_id="silk_board",
                    zone_name="Silk Board",
                    hour_utc=ts,
                    parameter="pm2_5",
                    unit="ug/m3",
                    source="openmeteo_air_quality",
                    source_type="model_forecast",
                    avg_value=30.0 + h,
                    min_value=30.0 + h,
                    max_value=30.0 + h,
                    measurement_count=1,
                    missing_count=0,
                    expected_count=1,
                    completeness_ratio=1.0,
                    data_quality_flag="complete",
                )
            )
            session.add(
                GoldHourlyWeather(
                    zone_id="silk_board",
                    zone_name="Silk Board",
                    hour_utc=ts,
                    parameter="wind_speed_10m",
                    unit="km/h",
                    source="openmeteo_weather",
                    source_type="model_forecast",
                    avg_value=9.5,
                    min_value=9.5,
                    max_value=9.5,
                    measurement_count=1,
                    missing_count=0,
                    expected_count=1,
                    completeness_ratio=1.0,
                    data_quality_flag="complete",
                )
            )

    out_dir = tmp_path / "features_out"
    exit_1 = build_features_cli_main(["--output-dir", str(out_dir)], pipeline=pipeline)
    assert exit_1 == 0
    csv_path = out_dir / "pm25_3h_features.csv"
    first_csv = csv_path.read_text(encoding="utf-8")

    exit_2 = build_features_cli_main(["--output-dir", str(out_dir)], pipeline=pipeline)
    assert exit_2 == 0
    second_csv = csv_path.read_text(encoding="utf-8")
    assert first_csv == second_csv

    # Verify --drop-missing-target filters 6 rows -> 3 rows (h=0,1,2 have targets h=3,4,5)
    filtered_out = tmp_path / "features_filtered"
    exit_3 = build_features_cli_main(
        ["--output-dir", str(filtered_out), "--drop-missing-target"],
        pipeline=pipeline,
    )
    assert exit_3 == 0
    filtered_df = pd.read_csv(filtered_out / "pm25_3h_features.csv")
    assert len(filtered_df) == 3
    assert list(filtered_df["target_pm2_5_3h"]) == [33.0, 34.0, 35.0]
    engine.dispose()


def test_multiple_weather_sources_require_explicit_selection_or_priority(
    tmp_path: Path,
    capsys,
) -> None:
    """Verify ambiguous weather sources raise explicitly instead of silent alphabetical choice."""
    t0 = datetime(2026, 12, 9, 18, 0, tzinfo=timezone.utc)
    aq_df = pd.DataFrame(
        [
            _aq_df_row(zone_id="hebbal", hour_utc=t0 + timedelta(hours=h), avg_value=20.0 + h)
            for h in range(4)
        ]
    )
    weather_df = pd.DataFrame(
        [
            {
                "zone_id": "hebbal",
                "hour_utc": t0,
                "parameter": "temperature_2m",
                "unit": "degC",
                "source": "alpha_weather",
                "source_type": "ground_observation",
                "avg_value": 19.5,
            },
            {
                "zone_id": "hebbal",
                "hour_utc": t0,
                "parameter": "temperature_2m",
                "unit": "degC",
                "source": "openmeteo_weather",
                "source_type": "model_forecast",
                "avg_value": 21.0,
            },
        ]
    )

    # Without explicit source or priority, ambiguity must raise AmbiguousWeatherSourceError
    with pytest.raises(AmbiguousWeatherSourceError, match="Ambiguous weather sources"):
        build_features_from_frames(aq_df, weather_df)

    # Explicit weather_source selects alpha_weather and preserves ground_observation provenance
    selected = build_features_from_frames(
        aq_df,
        weather_df,
        weather_source="alpha_weather",
    )
    row_t0 = selected[selected["timestamp_utc"] == t0].iloc[0]
    assert row_t0["temperature_2m"] == 19.5
    assert row_t0["weather_source"] == "alpha_weather"
    assert row_t0["weather_source_type"] == "ground_observation"
    assert row_t0["target_pm2_5_3h"] == 23.0  # Exact +3h across UTC day/IST midnight boundary

    # Explicit priority chooses highest-ranked source
    prioritized = build_features_from_frames(
        aq_df,
        weather_df,
        weather_source_priority=("openmeteo_weather", "alpha_weather"),
    )
    row_p = prioritized[prioritized["timestamp_utc"] == t0].iloc[0]
    assert row_p["temperature_2m"] == 21.0
    assert row_p["weather_source"] == "openmeteo_weather"
    assert row_p["weather_source_type"] == "model_forecast"

    # CLI surfaces ambiguity cleanly with exit code 1 when priority does not resolve conflict
    db_url = f"sqlite:///{(tmp_path / 'ambig_wx.db').as_posix()}"
    engine = create_db_engine(db_url)
    init_db(engine)
    session_factory = create_session_factory(engine)
    with session_scope(session_factory) as session:
        session.add(
            GoldHourlyAirQuality(
                zone_id="hebbal",
                zone_name="Hebbal",
                hour_utc=t0,
                parameter="pm2_5",
                unit="ug/m3",
                source="openmeteo_air_quality",
                source_type="model_forecast",
                avg_value=20.0,
                min_value=20.0,
                max_value=20.0,
                measurement_count=1,
                missing_count=0,
                expected_count=1,
                completeness_ratio=1.0,
                data_quality_flag="complete",
            )
        )
        for src, stype, temp in (
            ("alpha_weather", "ground_observation", 19.5),
            ("beta_weather", "model_forecast", 21.0),
        ):
            session.add(
                GoldHourlyWeather(
                    zone_id="hebbal",
                    zone_name="Hebbal",
                    hour_utc=t0,
                    parameter="temperature_2m",
                    unit="degC",
                    source=src,
                    source_type=stype,
                    avg_value=temp,
                    min_value=temp,
                    max_value=temp,
                    measurement_count=1,
                    missing_count=0,
                    expected_count=1,
                    completeness_ratio=1.0,
                    data_quality_flag="complete",
                )
            )

    pipeline = FeatureEngineeringPipeline(engine=engine)
    fail_code = build_features_cli_main(
        ["--output-dir", str(tmp_path / "out_fail"), "--weather-source-priority", "unrelated"],
        pipeline=pipeline,
    )
    assert fail_code == 1
    captured = capsys.readouterr()
    assert "Ambiguous weather sources" in captured.err

    ok_code = build_features_cli_main(
        ["--output-dir", str(tmp_path / "out_ok"), "--weather-source", "alpha_weather"],
        pipeline=pipeline,
    )
    assert ok_code == 0
    engine.dispose()
