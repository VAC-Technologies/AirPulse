"""Automated tests for AirPulse Milestone 6 MLflow experiment tracking."""

import json
from pathlib import Path

from mlflow.tracking import MlflowClient

from backend.app.models.predictor import PM25Predictor
from backend.app.models.tracking import MLflowExperimentTracker, resolve_tracking_uri
from backend.app.models.trainer import TrainingConfig
from backend.tests.test_forecasting import _build_synthetic_feature_frame
from scripts.track_experiments import main as track_cli_main
from scripts.train_models import main as train_cli_main


def test_mlflow_source_separation_params_metrics_and_artifacts(tmp_path: Path) -> None:
    """Verify separate experiments, params, metrics, duration, and artifacts."""
    ground_df = _build_synthetic_feature_frame(
        hours=96,
        zones=("hebbal", "vijayanagar"),
        source="openaq",
        source_type="ground_observation",
        offset=10.0,
    )
    forecast_df = _build_synthetic_feature_frame(
        hours=96,
        zones=("hebbal", "vijayanagar"),
        source="openmeteo_air_quality",
        source_type="model_forecast",
        offset=0.0,
    )

    tracking_uri = resolve_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow' / 'mlflow.db').as_posix()}")
    artifact_dir = tmp_path / "mlflow" / "artifacts"
    models_dir = tmp_path / "models"

    tracker = MLflowExperimentTracker(
        tracking_uri=tracking_uri,
        artifact_dir=artifact_dir,
        experiment_prefix="test_airpulse",
    )
    cfg = TrainingConfig(min_sufficient_hours=48, min_partition_rows=10, min_r2_samples=15)

    ground_report, ground_tracking = tracker.run_and_track(
        ground_df,
        source_type="ground_observation",
        training_config=cfg,
        models_dir=models_dir,
    )
    forecast_report, forecast_tracking = tracker.run_and_track(
        forecast_df,
        source_type="model_forecast",
        training_config=cfg,
        models_dir=models_dir,
    )

    assert ground_report.status == "completed"
    assert forecast_report.status == "completed"
    assert ground_tracking.experiment_name == "test_airpulse_ground_observation"
    assert forecast_tracking.experiment_name == "test_airpulse_model_forecast"
    assert len(ground_tracking.runs) == 3
    assert len(forecast_tracking.runs) == 3

    experiments = tracker.list_experiments()
    exp_names = {exp["name"] for exp in experiments}
    assert "test_airpulse_ground_observation" in exp_names
    assert "test_airpulse_model_forecast" in exp_names

    client = MlflowClient(tracking_uri=tracking_uri)
    rf_run_summary = next(r for r in ground_tracking.runs if r.model_name == "random_forest")
    rf_run = client.get_run(rf_run_summary.run_id)

    assert rf_run.data.params["model_name"] == "random_forest"
    assert rf_run.data.params["source_type"] == "ground_observation"
    assert rf_run.data.params["experiment_name"] == "test_airpulse_ground_observation"
    assert "pm2_5_current" in rf_run.data.params["feature_columns"]
    assert rf_run.data.params["model_n_estimators"] == "100"
    assert int(rf_run.data.params["training_dataset_size"]) > 0
    assert rf_run.data.tags["airpulse.production_ready"] == "false"

    assert "training_duration_seconds" in rf_run.data.metrics
    assert "val_mae" in rf_run.data.metrics
    assert "val_rmse" in rf_run.data.metrics
    assert "test_mae" in rf_run.data.metrics
    assert "test_rmse" in rf_run.data.metrics
    assert "test_r2" in rf_run.data.metrics

    # Verify MLflow artifacts AND preserved M5 joblib compatibility
    root_artifacts = {a.path for a in client.list_artifacts(rf_run_summary.run_id)}
    assert "reports" in root_artifacts
    assert "model_artifact" in root_artifacts
    model_files = {a.path for a in client.list_artifacts(rf_run_summary.run_id, "model_artifact")}
    assert "model_artifact/model.joblib" in model_files
    assert "model_artifact/metadata.json" in model_files

    predictor = PM25Predictor.from_store(
        source_type="ground_observation",
        model_name="random_forest",
        models_dir=models_dir,
    )
    sample_row = ground_df.dropna(subset=["pm2_5_current"]).iloc[20].to_dict()
    prediction = predictor.predict_one(sample_row)
    assert prediction.source_type == "ground_observation"
    assert prediction.model_version == rf_run_summary.model_version


def test_mlflow_insufficient_data_does_not_fabricate_metrics(tmp_path: Path) -> None:
    """Insufficient history logs skipped runs with dataset stats and no fake accuracy."""
    short_df = _build_synthetic_feature_frame(
        hours=24,
        zones=("hebbal",),
        source="openaq",
        source_type="ground_observation",
    )
    tracking_uri = resolve_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    tracker = MLflowExperimentTracker(
        tracking_uri=tracking_uri,
        artifact_dir=tmp_path / "artifacts",
        experiment_prefix="test_insufficient",
    )

    report, summary = tracker.run_and_track(
        short_df,
        source_type="ground_observation",
        models_dir=tmp_path / "models",
    )

    assert report.status == "insufficient_data"
    assert len(summary.runs) == 3

    client = MlflowClient(tracking_uri=tracking_uri)
    for run_summary in summary.runs:
        assert run_summary.status == "skipped_insufficient_data"
        mlflow_run = client.get_run(run_summary.run_id)
        assert mlflow_run.data.params["run_status"] == "skipped_insufficient_data"
        assert mlflow_run.data.params["is_dataset_sufficient"] == "False"
        assert mlflow_run.data.tags["airpulse.production_ready"] == "false"
        assert mlflow_run.data.metrics["dataset_distinct_hours"] == 21.0
        for forbidden in ("val_mae", "val_rmse", "test_mae", "test_rmse", "test_r2"):
            assert forbidden not in mlflow_run.data.metrics
        root_artifacts = {a.path for a in client.list_artifacts(run_summary.run_id)}
        assert "reports" in root_artifacts
        assert "model_artifact" not in root_artifacts


def test_track_experiments_cli_and_train_models_integration(tmp_path: Path, capsys) -> None:
    """Verify track_experiments CLI subcommands and train_models --track-mlflow."""
    df = _build_synthetic_feature_frame(
        hours=96,
        zones=("central_bengaluru", "vijayanagar"),
        source="openaq",
        source_type="ground_observation",
    )
    csv_path = tmp_path / "features.csv"
    df.to_csv(csv_path, index=False)

    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow' / 'mlflow.db').as_posix()}"
    artifact_dir = tmp_path / "mlflow" / "artifacts"
    models_dir = tmp_path / "models"

    rc_run = track_cli_main(
        [
            "run",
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
            "--tracking-uri",
            tracking_uri,
            "--artifact-dir",
            str(artifact_dir),
            "--experiment-prefix",
            "cli_exp",
            "--json",
        ]
    )
    assert rc_run == 0
    run_payload = json.loads(capsys.readouterr().out)
    assert len(run_payload) == 1
    assert len(run_payload[0]["mlflow_tracking"]["runs"]) == 2

    rc_exps = track_cli_main(
        [
            "experiments",
            "--tracking-uri",
            tracking_uri,
            "--artifact-dir",
            str(artifact_dir),
            "--json",
        ]
    )
    assert rc_exps == 0
    exps_payload = json.loads(capsys.readouterr().out)
    assert any(exp["name"] == "cli_exp_ground_observation" for exp in exps_payload)

    rc_runs = track_cli_main(
        [
            "runs",
            "--source-type",
            "ground_observation",
            "--experiment-prefix",
            "cli_exp",
            "--tracking-uri",
            tracking_uri,
            "--artifact-dir",
            str(artifact_dir),
            "--limit",
            "5",
            "--json",
        ]
    )
    assert rc_runs == 0
    runs_payload = json.loads(capsys.readouterr().out)
    assert len(runs_payload) == 2

    # Verify M5 train_models.py --track-mlflow flag also logs runs without breaking output
    rc_train = train_cli_main(
        [
            "--input-csv",
            str(csv_path),
            "--source-type",
            "ground_observation",
            "--model",
            "linear_regression",
            "--models-dir",
            str(models_dir),
            "--min-sufficient-hours",
            "48",
            "--min-r2-samples",
            "15",
            "--track-mlflow",
            "--mlflow-tracking-uri",
            tracking_uri,
            "--mlflow-artifact-dir",
            str(artifact_dir),
        ]
    )
    assert rc_train == 0
    capsys.readouterr()

    rc_runs_after = track_cli_main(
        [
            "runs",
            "--experiment",
            "airpulse_pm25_3h_ground_observation",
            "--tracking-uri",
            tracking_uri,
            "--artifact-dir",
            str(artifact_dir),
            "--json",
        ]
    )
    assert rc_runs_after == 0
    after_payload = json.loads(capsys.readouterr().out)
    assert len(after_payload) == 1
    assert after_payload[0]["model_name"] == "linear_regression"
