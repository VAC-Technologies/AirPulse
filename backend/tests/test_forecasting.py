"""Automated tests for AirPulse Milestone 5 PM2.5 forecasting pipeline."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import numpy as np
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
from backend.app.features.pipeline import FeatureEngineeringPipeline
from backend.app.models.artifacts import (
    ModelArtifactError,
    ModelArtifactStore,
    ModelNotFoundError,
)
from backend.app.models.data import (
    InsufficientDataError,
    SourceTypeError,
    chronological_train_val_test_split,
    prepare_forecasting_dataset,
    select_training_features,
    split_dataset_by_source_type,
)
from backend.app.models.estimators import PersistenceForecastModel
from backend.app.models.evaluation import compute_regression_metrics
from backend.app.models.predictor import (
    InvalidFeatureInputError,
    PM25Predictor,
    SourceTypeMismatchError,
)
from backend.app.models.trainer import ForecastTrainingPipeline, TrainingConfig
from scripts.predict_pm25 import main as predict_cli_main
from scripts.train_models import main as train_cli_main


def _build_synthetic_feature_frame(
    *,
    hours: int = 96,
    zones: tuple[str, ...] = ("hebbal", "vijayanagar"),
    source: str = "openaq",
    source_type: str = "ground_observation",
    unit: str = "ug/m3",
    offset: float = 0.0,
) -> pd.DataFrame:
    """Create leakage-free synthetic M4-schema feature rows for testing only."""
    t0 = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    rows: list[dict] = []
    for z_idx, zone_id in enumerate(zones):
        zone_bias = 5.0 * z_idx + offset
        for h in range(hours):
            ts = t0 + timedelta(hours=h)
            ist = ts + timedelta(hours=5, minutes=30)
            # Smooth deterministic signal so models can beat persistence cleanly
            pm_now = 35.0 + zone_bias + 8.0 * np.sin(2.0 * np.pi * h / 24.0) + 0.05 * h
            pm_prev1 = 35.0 + zone_bias + 8.0 * np.sin(2.0 * np.pi * (h - 1) / 24.0) + 0.05 * (h - 1)
            pm_prev2 = 35.0 + zone_bias + 8.0 * np.sin(2.0 * np.pi * (h - 2) / 24.0) + 0.05 * (h - 2)
            pm_target = (
                35.0
                + zone_bias
                + 8.0 * np.sin(2.0 * np.pi * (h + 3) / 24.0)
                + 0.05 * (h + 3)
            )
            rows.append(
                {
                    "zone_id": zone_id,
                    "zone_name": zone_id.title(),
                    "timestamp_utc": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "aq_source": source,
                    "aq_source_type": source_type,
                    "aq_unit": unit,
                    "weather_source": "openmeteo_weather",
                    "weather_source_type": "model_forecast",
                    "hour": ist.hour,
                    "day": ist.day,
                    "month": ist.month,
                    "weekday": ist.weekday(),
                    "is_weekend": int(ist.weekday() >= 5),
                    "pm2_5_current": float(round(pm_now, 4)),
                    "pm2_5_lag_1h": float(round(pm_prev1, 4)) if h >= 1 else np.nan,
                    "pm2_5_lag_2h": float(round(pm_prev2, 4)) if h >= 2 else np.nan,
                    "pm2_5_rolling_mean_3h": float(round((pm_now + pm_prev1 + pm_prev2) / 3.0, 4)),
                    "temperature_2m": float(22.0 + 4.0 * np.sin(2.0 * np.pi * h / 24.0)),
                    "relative_humidity_2m": float(60.0 - 10.0 * np.sin(2.0 * np.pi * h / 24.0)),
                    "wind_speed_10m": float(3.0 + (h % 5) * 0.4),
                    "target_pm2_5_3h": float(round(pm_target, 4)) if h < hours - 3 else np.nan,
                }
            )
    return pd.DataFrame(rows)


def test_persistence_baseline_predictions_and_validation() -> None:
    """Persistence model predicts latest pm2_5_current and rejects missing inputs."""
    df = pd.DataFrame(
        [
            {"zone_id": "hebbal", "pm2_5_current": 41.5},
            {"zone_id": "peenya", "pm2_5_current": 63.0},
        ]
    )
    model = PersistenceForecastModel().fit(df)
    preds = model.predict(df)
    np.testing.assert_allclose(preds, [41.5, 63.0])

    bad_df = pd.DataFrame([{"zone_id": "hebbal", "pm2_5_current": np.nan}])
    with pytest.raises(ValueError, match="missing or non-finite"):
        model.predict(bad_df)


def test_source_separation_blocks_mixed_ground_and_model_data(tmp_path: Path) -> None:
    """Ground observations and model forecasts must remain strictly isolated."""
    ground_df = _build_synthetic_feature_frame(
        hours=84,
        source="openaq",
        source_type="ground_observation",
        offset=15.0,
    )
    model_df = _build_synthetic_feature_frame(
        hours=84,
        source="openmeteo_air_quality",
        source_type="model_forecast",
        offset=0.0,
    )
    combined = pd.concat([ground_df, model_df], ignore_index=True)

    # require_pre_filtered=True must reject accidental mixed dataset
    with pytest.raises(SourceTypeError, match="exclusively"):
        prepare_forecasting_dataset(
            combined,
            source_type="ground_observation",
            require_pre_filtered=True,
        )

    partitions = split_dataset_by_source_type(combined)
    assert set(partitions.keys()) == {"ground_observation", "model_forecast"}

    store = ModelArtifactStore(tmp_path / "models")
    pipeline = ForecastTrainingPipeline(artifact_store=store)
    cfg = TrainingConfig(min_sufficient_hours=48, min_partition_rows=10, min_r2_samples=15)

    ground_report = pipeline.train_for_source_type(
        combined,
        source_type="ground_observation",
        config=cfg,
    )
    forecast_report = pipeline.train_for_source_type(
        combined,
        source_type="model_forecast",
        config=cfg,
    )

    assert ground_report.status == "completed"
    assert forecast_report.status == "completed"
    assert ground_report.data_summary.aq_sources_present == ["openaq"]
    assert forecast_report.data_summary.aq_sources_present == ["openmeteo_air_quality"]

    # Feeding a model_forecast row into a ground_observation predictor must error explicitly
    ground_predictor = PM25Predictor.from_store(
        source_type="ground_observation",
        model_name="random_forest",
        models_dir=tmp_path / "models",
    )
    mismatched_row = model_df.dropna(subset=["pm2_5_current"]).iloc[0].to_dict()
    with pytest.raises(SourceTypeMismatchError, match="does not match loaded model"):
        ground_predictor.predict_one(mismatched_row)


def test_chronological_splitting_and_embargo_enforcement() -> None:
    """Chronological splits preserve time order and enforce >= 3-hour embargoes."""
    raw = _build_synthetic_feature_frame(hours=80, zones=("hebbal", "peenya"))
    cleaned, _ = prepare_forecasting_dataset(raw, source_type="ground_observation")

    with pytest.raises(ValueError, match="must be >= horizon_hours"):
        chronological_train_val_test_split(cleaned, embargo_hours=2, horizon_hours=3)

    split = chronological_train_val_test_split(cleaned, embargo_hours=3, horizon_hours=3)
    train_max = pd.to_datetime(split.train_df["timestamp_utc"], utc=True).max()
    val_min = pd.to_datetime(split.val_df["timestamp_utc"], utc=True).min()
    val_max = pd.to_datetime(split.val_df["timestamp_utc"], utc=True).max()
    test_min = pd.to_datetime(split.test_df["timestamp_utc"], utc=True).min()

    assert train_max < val_min < val_max < test_min
    assert (val_min - train_max) >= timedelta(hours=3)
    assert (test_min - val_max) >= timedelta(hours=3)
    assert split.train_val_gap_hours >= 3.0
    assert split.val_test_gap_hours >= 3.0
    assert split.embargo_dropped_timestamps > 0

    # Short span that cannot fit two 3h embargoes must raise InsufficientDataError
    short_df = cleaned[cleaned["timestamp_utc"] <= cleaned["timestamp_utc"].min() + timedelta(hours=5)]
    with pytest.raises(InsufficientDataError):
        chronological_train_val_test_split(short_df, embargo_hours=3, horizon_hours=3)


def test_missing_invalid_duplicates_and_no_training_leakage(tmp_path: Path) -> None:
    """Verify cleaning, feature selection isolation, and zero future-data leakage."""
    raw = _build_synthetic_feature_frame(hours=90, zones=("hebbal", "rajajinagar"))
    # Inject duplicate row, negative value row, all-NaN feature column, and missing target
    dup_row = raw.iloc[5].copy()
    raw_with_issues = pd.concat([raw, pd.DataFrame([dup_row])], ignore_index=True)
    raw_with_issues.loc[10, "pm2_5_current"] = -5.0
    raw_with_issues["always_missing_sensor"] = np.nan

    cleaned, summary = prepare_forecasting_dataset(
        raw_with_issues,
        source_type="ground_observation",
    )
    assert summary.duplicate_rows_dropped == 1
    assert summary.invalid_value_rows_dropped == 1
    assert summary.missing_target_rows_dropped >= 6  # 3 trailing hours x 2 zones

    split = chronological_train_val_test_split(cleaned, embargo_hours=3, horizon_hours=3)
    cols, cat_cols, num_cols = select_training_features(split.train_df)
    assert "always_missing_sensor" not in num_cols
    assert "target_pm2_5_3h" not in cols
    assert "timestamp_utc" not in cols
    assert cat_cols == ["zone_id"]

    # Leakage test: mutate validation + test future targets wildly and retrain; train model must be bit-identical
    clean_raw, _ = prepare_forecasting_dataset(raw, source_type="ground_observation")
    raw_split = chronological_train_val_test_split(clean_raw, embargo_hours=3, horizon_hours=3)
    mutated = raw.copy()
    cutoff_ts = pd.to_datetime(raw_split.train_df["timestamp_utc"], utc=True).max()
    mutated_ts = pd.to_datetime(mutated["timestamp_utc"], utc=True)
    mutated.loc[
        (mutated_ts > cutoff_ts) & mutated["target_pm2_5_3h"].notna(),
        "target_pm2_5_3h",
    ] = 9999.0
    mutated.loc[mutated_ts > cutoff_ts, "temperature_2m"] = -100.0

    store_clean = ModelArtifactStore(tmp_path / "clean")
    store_mut = ModelArtifactStore(tmp_path / "mutated")
    cfg = TrainingConfig(min_sufficient_hours=48, min_partition_rows=10, min_r2_samples=15)

    r1 = ForecastTrainingPipeline(artifact_store=store_clean).train_for_source_type(
        raw,
        source_type="ground_observation",
        model_names=("random_forest", "linear_regression"),
        config=cfg,
    )
    r2 = ForecastTrainingPipeline(artifact_store=store_mut).train_for_source_type(
        mutated,
        source_type="ground_observation",
        model_names=("random_forest", "linear_regression"),
        config=cfg,
    )

    sample_row = raw_split.train_df.iloc[-1].to_dict()
    for m_name in ("random_forest", "linear_regression"):
        p1 = PM25Predictor(r1.models[m_name].artifact).predict_one(sample_row)
        p2 = PM25Predictor(r2.models[m_name].artifact).predict_one(sample_row)
        assert p1.predicted_pm2_5 == pytest.approx(p2.predicted_pm2_5, abs=1e-9)


def test_sufficiency_guards_and_r2_omission(tmp_path: Path) -> None:
    """Insufficient history suppresses misleading metrics and R2 when sample count is small."""
    # Small 24-hour dataset fails default 72h sufficiency guard
    small_df = _build_synthetic_feature_frame(hours=24, zones=("hebbal",))
    store = ModelArtifactStore(tmp_path / "models")
    pipeline = ForecastTrainingPipeline(artifact_store=store)

    report = pipeline.train_for_source_type(small_df, source_type="ground_observation")
    assert report.status == "insufficient_data"
    assert report.is_dataset_sufficient is False
    assert report.sufficiency_warnings
    for outcome in report.models.values():
        assert outcome.status == "skipped_insufficient_data"
        assert outcome.validation_metrics is None
        assert outcome.test_metrics is None

    # Metric-level R2 guard on small sample or zero variance
    small_metrics = compute_regression_metrics([10.0, 12.0, 14.0], [10.5, 11.5, 13.5], min_r2_samples=30)
    assert small_metrics["r2"] is None
    assert "below minimum threshold" in small_metrics["r2_omitted_reason"]

    zero_var = compute_regression_metrics([25.0] * 35, [24.0] * 35, min_r2_samples=30)
    assert zero_var["r2"] is None
    assert "zero variance" in zero_var["r2_omitted_reason"]


def test_artifact_persistence_loading_and_predictor_errors(tmp_path: Path) -> None:
    """Artifacts save/load versioned files cleanly and validate inference inputs."""
    df = _build_synthetic_feature_frame(
        hours=96,
        zones=("hebbal", "central_bengaluru"),
        source="openmeteo_air_quality",
        source_type="model_forecast",
    )
    models_dir = tmp_path / "models"
    store = ModelArtifactStore(models_dir)
    cfg = TrainingConfig(min_sufficient_hours=48, min_partition_rows=10, min_r2_samples=15)

    report = ForecastTrainingPipeline(artifact_store=store).train_for_source_type(
        df,
        source_type="model_forecast",
        model_names=("persistence", "linear_regression", "random_forest"),
        config=cfg,
    )
    assert report.status == "completed"

    rf_outcome = report.models["random_forest"]
    assert rf_outcome.status == "trained"
    assert rf_outcome.artifact is not None
    assert rf_outcome.artifact.model_path.exists()
    assert rf_outcome.artifact.metadata_path.exists()
    assert rf_outcome.test_metrics is not None
    assert rf_outcome.test_metrics["r2"] is not None

    saved_meta = json.loads(rf_outcome.artifact.metadata_path.read_text(encoding="utf-8"))
    assert saved_meta["source_type"] == "model_forecast"
    assert saved_meta["model_name"] == "random_forest"
    assert "pm2_5_current" in saved_meta["feature_columns"]
    assert "target_pm2_5_3h" not in saved_meta["feature_columns"]

    # Load via store and predict with missing optional feature (should impute and warn)
    predictor = PM25Predictor.from_store(
        source_type="model_forecast",
        model_name="random_forest",
        models_dir=models_dir,
    )
    valid_row = df.dropna(subset=["pm2_5_current"]).iloc[20].to_dict()
    valid_row.pop("temperature_2m", None)

    result = predictor.predict_one(valid_row)
    assert result.zone_id == valid_row["zone_id"]
    assert result.horizon_hours == 3
    assert result.source_type == "model_forecast"
    assert (
        pd.Timestamp(result.prediction_timestamp_utc)
        - pd.Timestamp(result.origin_timestamp_utc)
    ) == timedelta(hours=3)
    assert "temperature_2m" in result.metadata["missing_optional_features"]

    # Missing required feature raises explicit error
    invalid_row = dict(valid_row)
    invalid_row.pop("pm2_5_current")
    with pytest.raises(InvalidFeatureInputError, match="pm2_5_current"):
        predictor.predict_one(invalid_row)

    # Missing model raises ModelNotFoundError
    with pytest.raises(ModelNotFoundError):
        PM25Predictor.from_store(
            source_type="ground_observation",
            model_name="random_forest",
            models_dir=models_dir,
        )

    # Corrupt latest.json raises ModelArtifactError
    latest_file = models_dir / "model_forecast" / "random_forest" / "latest.json"
    latest_file.write_text("{not_valid_json", encoding="utf-8")
    with pytest.raises(ModelArtifactError, match="Corrupt latest.json"):
        PM25Predictor.from_store(
            source_type="model_forecast",
            model_name="random_forest",
            models_dir=models_dir,
        )


def test_train_and_predict_cli_end_to_end(tmp_path: Path, capsys) -> None:
    """Verify CLI training, --require-sufficient exit code, and CLI prediction end to end."""
    df = _build_synthetic_feature_frame(
        hours=96,
        zones=("central_bengaluru", "vijayanagar"),
        source="openaq",
        source_type="ground_observation",
    )
    csv_path = tmp_path / "features.csv"
    df.to_csv(csv_path, index=False)
    models_dir = tmp_path / "models"

    # Insufficient check triggers exit code 2 when --require-sufficient is set with high threshold
    rc_insufficient = train_cli_main(
        [
            "--input-csv",
            str(csv_path),
            "--source-type",
            "ground_observation",
            "--models-dir",
            str(models_dir),
            "--min-sufficient-hours",
            "200",
            "--require-sufficient",
        ]
    )
    assert rc_insufficient == 2

    # Sufficient training run saves artifacts and prints metrics
    rc_train = train_cli_main(
        [
            "--input-csv",
            str(csv_path),
            "--source-type",
            "ground_observation",
            "--model",
            "persistence",
            "--model",
            "random_forest",
            "--models-dir",
            str(models_dir),
            "--min-sufficient-hours",
            "48",
            "--min-r2-samples",
            "15",
        ]
    )
    assert rc_train == 0
    capsys.readouterr()

    rc_pred = predict_cli_main(
        [
            "--zone",
            "central_bengaluru",
            "--source-type",
            "ground_observation",
            "--model",
            "random_forest",
            "--models-dir",
            str(models_dir),
            "--input-csv",
            str(csv_path),
            "--json",
        ]
    )
    assert rc_pred == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["zone_id"] == "central_bengaluru"
    assert payload["source_type"] == "ground_observation"
    assert payload["horizon_hours"] == 3
    assert isinstance(payload["predicted_pm2_5"], float)


def test_from_db_integration_without_mutating_gold_tables(tmp_path: Path, capsys) -> None:
    """Verify M4 Gold DB -> M5 training -> M5 prediction works read-only on isolated SQLite."""
    engine = create_db_engine(f"sqlite:///{(tmp_path / 'test_m5.db').as_posix()}")
    init_db(engine)
    session_factory = create_session_factory(engine)
    t0 = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)

    aq_rows: list[GoldHourlyAirQuality] = []
    weather_rows: list[GoldHourlyWeather] = []
    for zone_id in ("hebbal", "peenya"):
        for h in range(84):
            hour_ts = t0 + timedelta(hours=h)
            val = 40.0 + (5.0 if zone_id == "peenya" else 0.0) + 6.0 * np.sin(2.0 * np.pi * h / 24.0)
            aq_rows.append(
                GoldHourlyAirQuality(
                    zone_id=zone_id,
                    zone_name=zone_id.title(),
                    hour_utc=hour_ts,
                    parameter="pm2_5",
                    unit="ug/m3",
                    source="openaq",
                    source_type="ground_observation",
                    avg_value=float(round(val, 4)),
                    min_value=float(round(val, 4)),
                    max_value=float(round(val, 4)),
                    measurement_count=1,
                    missing_count=0,
                    data_quality_flag="valid",
                )
            )
            weather_rows.append(
                GoldHourlyWeather(
                    zone_id=zone_id,
                    zone_name=zone_id.title(),
                    hour_utc=hour_ts,
                    parameter="temperature_2m",
                    unit="degC",
                    source="openmeteo_weather",
                    source_type="model_forecast",
                    avg_value=float(24.0 + 3.0 * np.sin(2.0 * np.pi * h / 24.0)),
                    min_value=24.0,
                    max_value=24.0,
                    measurement_count=1,
                    missing_count=0,
                    data_quality_flag="valid",
                )
            )

    with session_scope(session_factory) as session:
        session.add_all(aq_rows)
        session.add_all(weather_rows)

    fp = FeatureEngineeringPipeline(engine=engine)
    models_dir = tmp_path / "db_models"
    rc_train = train_cli_main(
        [
            "--from-db",
            "--source-type",
            "ground_observation",
            "--model",
            "persistence",
            "--model",
            "linear_regression",
            "--models-dir",
            str(models_dir),
            "--min-sufficient-hours",
            "48",
            "--min-r2-samples",
            "15",
        ],
        feature_pipeline=fp,
    )
    assert rc_train == 0
    capsys.readouterr()

    rc_pred = predict_cli_main(
        [
            "--from-db",
            "--zone",
            "peenya",
            "--source-type",
            "ground_observation",
            "--model",
            "linear_regression",
            "--models-dir",
            str(models_dir),
            "--json",
        ],
        feature_pipeline=fp,
    )
    assert rc_pred == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["zone_id"] == "peenya"
    assert payload["model_name"] == "linear_regression"
    assert payload["source_type"] == "ground_observation"
    engine.dispose()
