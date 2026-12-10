"""Automated tests for AirPulse Milestone 7 model monitoring."""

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
from backend.app.models.artifacts import ModelArtifactStore
from backend.app.models.data import SourceTypeError
from backend.app.models.predictor import PredictionResult
from backend.app.models.trainer import ForecastTrainingPipeline, TrainingConfig
from backend.app.monitoring.data_quality import evaluate_data_quality
from backend.app.monitoring.drift import evaluate_feature_drift
from backend.app.monitoring.model_health import evaluate_model_health
from backend.app.monitoring.prediction_monitor import (
    evaluate_prediction_health,
    load_prediction_history,
    prediction_log_path,
    record_prediction_events,
)
from backend.app.monitoring.service import ModelMonitoringService, MonitoringConfig
from backend.tests.test_forecasting import _build_synthetic_feature_frame
from scripts.run_monitoring import main as monitoring_cli_main


def test_data_quality_checks_invalid_duplicates_ranges_and_staleness() -> None:
    """Data quality reports missingness, duplicates, invalid PM2.5, ranges, and staleness."""
    df = _build_synthetic_feature_frame(
        hours=24,
        zones=("hebbal", "vijayanagar"),
        source="openaq",
        source_type="ground_observation",
    )
    dup_row = df.iloc[2].copy()
    dirty = pd.concat([df, pd.DataFrame([dup_row])], ignore_index=True)
    dirty.loc[4, "pm2_5_current"] = -4.2
    dirty.loc[5, "pm2_5_current"] = np.nan
    dirty.loc[6, "relative_humidity_2m"] = 125.0
    dirty.loc[7, "timestamp_utc"] = "not-a-timestamp"

    now_utc = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
    result = evaluate_data_quality(
        dirty,
        source_type="ground_observation",
        staleness_threshold_hours=6.0,
        now_utc=now_utc,
        require_single_source_type=True,
    )

    assert result.status == "critical"
    assert result.total_rows == len(dirty)
    assert result.duplicate_row_count == 1
    assert result.negative_pm25_count == 1
    assert result.missing_pm25_count == 1
    assert result.invalid_timestamp_count == 1
    assert result.out_of_range_counts["pm2_5_current"] == 1
    assert result.out_of_range_counts["relative_humidity_2m"] == 1
    assert result.is_stale is True
    assert "whitefield" in result.uncovered_zones
    assert result.zone_coverage["hebbal"]["row_count"] > 0
    assert result.errors
    assert result.warnings

    # Mixed source types must raise SourceTypeError when require_single_source_type=True
    mixed = pd.concat(
        [
            df,
            _build_synthetic_feature_frame(
                hours=10,
                zones=("hebbal",),
                source="openmeteo_air_quality",
                source_type="model_forecast",
            ),
        ],
        ignore_index=True,
    )
    with pytest.raises(SourceTypeError):
        evaluate_data_quality(
            mixed,
            source_type="ground_observation",
            require_single_source_type=True,
        )


def test_feature_drift_detection_and_insufficient_sample_guards() -> None:
    """PSI drift triggers on shifted distributions and withholds signals on sparse slices."""
    ref_df = _build_synthetic_feature_frame(
        hours=40,
        zones=("hebbal", "peenya"),
        source="openaq",
        source_type="ground_observation",
        offset=0.0,
    )
    # Insufficient current sample size -> insufficient_data, never report drift
    tiny_curr = ref_df.iloc[:10].copy()
    tiny_report = evaluate_feature_drift(
        ref_df,
        tiny_curr,
        source_type="ground_observation",
        min_reference_samples=30,
        min_current_samples=20,
    )
    assert tiny_report.status == "insufficient_data"
    assert tiny_report.drift_detected is None

    # Shifted current distribution -> significant drift on pm2_5_current and temperature_2m
    shifted_curr = _build_synthetic_feature_frame(
        hours=30,
        zones=("hebbal", "peenya"),
        source="openaq",
        source_type="ground_observation",
        offset=45.0,
    )
    shifted_curr["temperature_2m"] = shifted_curr["temperature_2m"] + 12.0
    shifted_curr["constant_sensor"] = 5.0
    ref_with_const = ref_df.copy()
    ref_with_const["constant_sensor"] = 5.0

    drift_report = evaluate_feature_drift(
        ref_with_const,
        shifted_curr,
        source_type="ground_observation",
        psi_warning_threshold=0.1,
        psi_critical_threshold=0.25,
        min_reference_samples=30,
        min_current_samples=20,
        min_zone_samples=20,
    )
    assert drift_report.status == "significant_drift"
    assert drift_report.drift_detected is True
    assert "pm2_5_current" in drift_report.drifted_features
    assert drift_report.feature_reports["pm2_5_current"].psi >= 0.25
    assert drift_report.feature_reports["constant_sensor"].status == "not_applicable"
    assert drift_report.zone_drift["hebbal"]["status"] == "significant_drift"
    assert "does not prove" in drift_report.interpretation_note


def test_prediction_monitoring_and_corrupt_history_handling(tmp_path: Path) -> None:
    """Prediction monitoring handles empty logs, corrupt JSONL lines, invalid values, and shifts."""
    empty_res = evaluate_prediction_health(None, source_type="ground_observation")
    assert empty_res.status == "no_predictions"
    assert empty_res.prediction_count == 0
    assert empty_res.mean is None

    events = [
        PredictionResult(
            zone_id="hebbal",
            origin_timestamp_utc="2026-12-10T00:00:00+00:00",
            prediction_timestamp_utc="2026-12-10T03:00:00+00:00",
            horizon_hours=3,
            source_type="ground_observation",
            predicted_pm2_5=42.0 + float(i),
            unit="ug/m3",
            model_name="random_forest",
            model_version="v1",
            artifact_dir="models/ground_observation/random_forest/v1",
        )
        for i in range(25)
    ]
    log_file = record_prediction_events(
        events,
        monitoring_dir=tmp_path,
        source_type="ground_observation",
    )
    # Append one corrupt JSONL line and one invalid negative prediction
    with log_file.open("a", encoding="utf-8") as handle:
        handle.write("{corrupt json line\n")
        handle.write(
            json.dumps(
                {
                    "zone_id": "peenya",
                    "origin_timestamp_utc": "2026-12-10T01:00:00+00:00",
                    "prediction_timestamp_utc": "2026-12-10T04:00:00+00:00",
                    "horizon_hours": 3,
                    "source_type": "ground_observation",
                    "predicted_pm2_5": -3.5,
                    "model_name": "random_forest",
                    "model_version": "v1",
                }
            )
            + "\n"
        )

    loaded_df, load_warnings = load_prediction_history(
        tmp_path,
        source_type="ground_observation",
    )
    assert len(loaded_df) == 26
    assert any("Skipped 1 corrupt JSONL line" in w for w in load_warnings)

    ref_preds = pd.DataFrame(
        [
            {
                "zone_id": "hebbal",
                "source_type": "ground_observation",
                "predicted_pm2_5": 10.0 + float(i % 5),
                "model_name": "random_forest",
                "model_version": "v0",
            }
            for i in range(25)
        ]
    )
    health = evaluate_prediction_health(
        loaded_df,
        source_type="ground_observation",
        reference_predictions=ref_preds,
        min_shift_samples=20,
    )
    assert health.status == "critical"
    assert health.prediction_count == 26
    assert health.negative_count == 1
    assert health.distribution_shift["status"] == "significant_shift"
    assert "hebbal" in health.by_zone
    assert "random_forest" in health.by_model

    # Source-type mismatch in prediction logs raises SourceTypeError
    with pytest.raises(SourceTypeError):
        record_prediction_events(
            [
                {
                    "zone_id": "hebbal",
                    "source_type": "model_forecast",
                    "predicted_pm2_5": 25.0,
                }
            ],
            monitoring_dir=tmp_path,
            source_type="ground_observation",
        )


def test_model_artifact_health_checks_sufficiency_and_corruption(tmp_path: Path) -> None:
    """Artifact health rejects unvalidated artifacts for production and detects corruption."""
    models_dir = tmp_path / "models"
    missing_health = evaluate_model_health(
        source_type="ground_observation",
        models_dir=models_dir,
    )
    assert missing_health.status == "no_artifacts"
    assert missing_health.production_eligible_count == 0

    # Train preliminary model on insufficient history (allow_insufficient_data=True)
    short_df = _build_synthetic_feature_frame(
        hours=30,
        zones=("hebbal", "vijayanagar"),
        source="openaq",
        source_type="ground_observation",
    )
    store = ModelArtifactStore(models_dir)
    pipeline = ForecastTrainingPipeline(artifact_store=store)
    pipeline.train_for_source_type(
        short_df,
        source_type="ground_observation",
        model_names=("persistence", "random_forest"),
        config=TrainingConfig(
            min_sufficient_hours=72,
            min_partition_rows=10,
            min_r2_samples=30,
            allow_insufficient_data=True,
        ),
    )

    unval_health = evaluate_model_health(
        source_type="ground_observation",
        models_dir=models_dir,
        model_names=("persistence", "random_forest"),
        input_df=short_df,
    )
    assert unval_health.status == "unvalidated_artifacts"
    assert unval_health.available_model_count == 2
    assert unval_health.production_eligible_count == 0
    assert unval_health.models["random_forest"].status == "unvalidated_artifact"
    assert unval_health.models["random_forest"].production_eligible is False
    assert unval_health.degradation_status == "undetermined_insufficient_ground_truth"

    # Train validated artifact on sufficient synthetic history -> production_eligible=True
    long_df = _build_synthetic_feature_frame(
        hours=96,
        zones=("hebbal", "vijayanagar"),
        source="openmeteo_air_quality",
        source_type="model_forecast",
    )
    pipeline.train_for_source_type(
        long_df,
        source_type="model_forecast",
        model_names=("random_forest",),
        config=TrainingConfig(min_sufficient_hours=48, min_partition_rows=10, min_r2_samples=15),
    )
    val_health = evaluate_model_health(
        source_type="model_forecast",
        models_dir=models_dir,
        model_names=("random_forest",),
        input_df=long_df,
    )
    assert val_health.status == "healthy"
    assert val_health.production_eligible_count == 1
    assert val_health.models["random_forest"].production_eligible is True

    # Missing required feature makes model schema-incompatible -> unhealthy
    incompat_df = long_df.drop(columns=["pm2_5_current"])
    incompat_health = evaluate_model_health(
        source_type="model_forecast",
        models_dir=models_dir,
        model_names=("random_forest",),
        input_df=incompat_df,
    )
    assert incompat_health.status == "critical"
    assert incompat_health.models["random_forest"].status == "unhealthy"
    assert incompat_health.models["random_forest"].feature_compatible is False

    # Corrupt latest.json is reported as critical unhealthy
    latest_file = models_dir / "model_forecast" / "random_forest" / "latest.json"
    latest_file.write_text("{bad json", encoding="utf-8")
    corrupt_health = evaluate_model_health(
        source_type="model_forecast",
        models_dir=models_dir,
        model_names=("random_forest",),
    )
    assert corrupt_health.status == "critical"
    assert corrupt_health.unhealthy_model_count == 1


def test_monitoring_service_reports_cli_and_from_db_isolation(tmp_path: Path, capsys) -> None:
    """Service generates isolated JSON/MD reports, supports history, and runs via CLI."""
    ground_df = _build_synthetic_feature_frame(
        hours=40,
        zones=("hebbal", "vijayanagar"),
        source="openaq",
        source_type="ground_observation",
    )
    forecast_df = _build_synthetic_feature_frame(
        hours=84,
        zones=("hebbal", "vijayanagar"),
        source="openmeteo_air_quality",
        source_type="model_forecast",
    )
    combined = pd.concat([ground_df, forecast_df], ignore_index=True)
    csv_path = tmp_path / "features.csv"
    combined.to_csv(csv_path, index=False)

    models_dir = tmp_path / "models"
    out_dir = tmp_path / "monitoring_out"
    service = ModelMonitoringService(models_dir=models_dir, output_dir=out_dir)

    reports = service.monitor_all_sources(
        combined,
        config=MonitoringConfig(
            min_sufficient_hours=72,
            staleness_hours=10_000.0,
            min_drift_reference_samples=30,
            min_drift_current_samples=20,
        ),
        save_outputs=True,
    )
    assert set(reports.keys()) == {"ground_observation", "model_forecast"}
    assert reports["ground_observation"].overall_status == "insufficient_data"
    assert reports["ground_observation"].data_sufficiency["observed_distinct_hours"] == 40
    assert reports["ground_observation"].data_sufficiency["valid_target_rows"] == 74
    assert reports["ground_observation"].drift.status == "insufficient_data"
    assert reports["ground_observation"].report_json_path.exists()
    assert reports["ground_observation"].report_markdown_path.exists()
    assert reports["model_forecast"].data_sufficiency["is_sufficient"] is True

    # CLI run + --json + --history + --latest
    rc_cli = monitoring_cli_main(
        [
            "--input-csv",
            str(csv_path),
            "--source-type",
            "ground_observation",
            "--models-dir",
            str(models_dir),
            "--output-dir",
            str(out_dir),
            "--json",
        ]
    )
    assert rc_cli == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert len(cli_payload) == 1
    assert cli_payload[0]["source_type"] == "ground_observation"
    assert cli_payload[0]["accuracy_evaluation_status"] == "insufficient_ground_truth_history"

    rc_hist = monitoring_cli_main(
        [
            "--history",
            "--output-dir",
            str(out_dir),
            "--models-dir",
            str(models_dir),
            "--json",
        ]
    )
    assert rc_hist == 0
    hist_payload = json.loads(capsys.readouterr().out)
    assert len(hist_payload) >= 2

    # Read-only Gold DB integration check
    engine = create_db_engine(f"sqlite:///{(tmp_path / 'mon_test.db').as_posix()}")
    init_db(engine)
    session_factory = create_session_factory(engine)
    t0 = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    with session_scope(session_factory) as session:
        for h in range(12):
            ts = t0 + timedelta(hours=h)
            session.add(
                GoldHourlyAirQuality(
                    zone_id="hebbal",
                    zone_name="Hebbal",
                    hour_utc=ts,
                    parameter="pm2_5",
                    unit="ug/m3",
                    source="openaq",
                    source_type="ground_observation",
                    avg_value=45.0 + h,
                    min_value=45.0 + h,
                    max_value=45.0 + h,
                    measurement_count=1,
                    missing_count=0,
                    data_quality_flag="valid",
                )
            )
            session.add(
                GoldHourlyWeather(
                    zone_id="hebbal",
                    zone_name="Hebbal",
                    hour_utc=ts,
                    parameter="temperature_2m",
                    unit="degC",
                    source="openmeteo_weather",
                    source_type="model_forecast",
                    avg_value=24.0,
                    min_value=24.0,
                    max_value=24.0,
                    measurement_count=1,
                    missing_count=0,
                    data_quality_flag="valid",
                )
            )

    fp = FeatureEngineeringPipeline(engine=engine)
    rc_db = monitoring_cli_main(
        [
            "--from-db",
            "--source-type",
            "ground_observation",
            "--models-dir",
            str(models_dir),
            "--output-dir",
            str(out_dir),
            "--no-save",
            "--json",
        ],
        feature_pipeline=fp,
    )
    assert rc_db == 0
    db_payload = json.loads(capsys.readouterr().out)
    assert db_payload[0]["data_sufficiency"]["status"] == "insufficient_data"
    assert db_payload[0]["data_quality"]["total_rows"] == 12
