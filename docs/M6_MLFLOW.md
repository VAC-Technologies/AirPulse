# AirPulse Milestone 6 — MLflow Experiment Tracking

## 1. Setup & Local Tracking Configuration

Milestone 6 adds local MLflow experiment tracking (`backend/app/models/tracking.py`, `scripts/track_experiments.py`) on top of Milestone 5's forecasting pipeline without modifying existing model estimators, artifact layouts, or `PM25Predictor`.

Configuration variables in `.env.example` / `Settings`:
- `MLFLOW_TRACKING_URI` (default: `sqlite:///mlflow/mlflow.db`) — local SQLite tracking backend inside `mlflow/`.
- `MLFLOW_ARTIFACT_DIR` (default: `mlflow/artifacts`) — local artifact directory per experiment.
- `MLFLOW_EXPERIMENT_PREFIX` (default: `airpulse_pm25_3h`) — base experiment prefix.

Both `mlflow/` and `mlruns/` are excluded in `.gitignore` so local tracking databases and logged artifacts are never committed to Git. No cloud tracking services are required.

---

## 2. Source-Separated Experiments

Every `aq_source_type` logs strictly to its own experiment:
- `ground_observation` (`openaq`) → `<MLFLOW_EXPERIMENT_PREFIX>_ground_observation`
- `model_forecast` (`openmeteo_air_quality`) → `<MLFLOW_EXPERIMENT_PREFIX>_model_forecast`

Training data and evaluation metrics are never merged across source types.

---

## 3. Logged Parameters, Metrics, and Artifacts

Each `MLflowExperimentTracker.track_source_report()` call logs one MLflow run per requested model (`persistence`, `linear_regression`, `random_forest`):
- **Parameters & Tags:** `experiment_name`, `model_name`, `source_type`, `run_status`, `report_status`, `horizon_hours`, `training_timestamp_utc`, `training_dataset_size`, `eligible_rows`, `distinct_hours`, `zones_present`, `aq_sources_present`, `data_time_range_start_utc`, `data_time_range_end_utc`, `feature_columns`, model hyperparameters, `model_version`, `artifact_dir`, and `airpulse.production_ready=false`.
- **Metrics:** dataset diagnostics (`dataset_total_input_rows`, `dataset_source_filtered_rows`, `dataset_eligible_rows`, `dataset_distinct_hours`, `dataset_zones_count`, split sizes), `training_duration_seconds`, and validation/test `MAE`, `RMSE`, baseline deltas, and conditionally gated `R²` **only when available**.
- **Artifacts:**
  - `reports/training_summary.json` (logged on every run, including skipped runs, with full feature lists and sufficiency warnings).
  - `model_artifact/{model.joblib, metadata.json}` (logged alongside the preserved M5 artifact under `models/<source_type>/<model_name>/<version>/` so `PM25Predictor` continues working unchanged).

---

## 4. Handling Insufficient Real History

When dataset history falls below `FORECAST_MIN_SUFFICIENT_HOURS` (default `72h`) or fails split requirements:
- The run is logged with `run_status="skipped_insufficient_data"`, `airpulse.is_dataset_sufficient="false"`, and `airpulse.production_ready="false"`.
- Dataset volume and coverage counts are logged alongside `reports/training_summary.json`.
- No fabricated evaluation metrics (`val_mae`, `test_mae`, `test_r2`, etc.) or model binaries are logged.

---

## 5. CLI Commands

```powershell
# Run M5 training/audit across both source types (read-only from Gold DB) and log MLflow runs
.\venv\Scripts\python.exe scripts/track_experiments.py run --source-type all --from-db --no-save

# Run from saved feature CSV and persist M5 joblib artifacts + MLflow runs
.\venv\Scripts\python.exe scripts/track_experiments.py run --source-type ground_observation

# Or opt into MLflow logging directly from M5 train_models.py
.\venv\Scripts\python.exe scripts/train_models.py --source-type all --from-db --no-save --track-mlflow

# List available MLflow experiments
.\venv\Scripts\python.exe scripts/track_experiments.py experiments

# Display recent logged MLflow runs (optionally filtered by source type or experiment)
.\venv\Scripts\python.exe scripts/track_experiments.py runs --limit 20
.\venv\Scripts\python.exe scripts/track_experiments.py runs --source-type ground_observation --limit 10
```

Optionally launch the local MLflow UI to browse logged experiments:

```powershell
.\venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db
```

---

## 6. Current Limitations

- Because current real Bengaluru `ground_observation` (`~35h`+) and `model_forecast` (`45h`) datasets remain below `FORECAST_MIN_SUFFICIENT_HOURS=72` (and well below 14–30 days), real-data MLflow runs record `skipped_insufficient_data` with dataset diagnostics only until multi-week automated collection accrues.
- Model registry promotion workflows, drift detection, and scheduled retraining remain planned for later milestones.
