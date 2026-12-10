# AirPulse Milestone 5 — PM2.5 Forecasting MVP

## 1. Architecture Overview

Milestone 5 (`backend/app/models/`, `scripts/train_models.py`, `scripts/predict_pm25.py`) consumes the leakage-free 3-hour forecasting features produced by Milestone 4 (`backend/app/features/pipeline.py` / `data/gold/features/pm25_3h_features.csv`) and trains, evaluates, versions, and serves forecasting models without touching Bronze, Silver, Gold, or ingestion state.

```text
M4 Feature Dataset (CSV or read-only Gold build)
        │
        ▼
  Strict Source Separation (data.py)
  ├─ ground_observation (OpenAQ)
  └─ model_forecast     (Open-Meteo Air Quality)
        │
        ▼
  Validation, Cleaning & Feature Selection (data.py)
  • Chronological sorting + (zone_id, timestamp_utc) deduplication
  • Drop null/negative/non-finite pm2_5_current or target_pm2_5_3h
  • Select available non-target features strictly from training split
        │
        ▼
  Embargoed Chronological Split (train / >=3h embargo / val / >=3h embargo / test)
        │
        ▼
  Sufficiency Guards & Model Fitting (evaluation.py, estimators.py, trainer.py)
  • Persistence Baseline (pm2_5_current)
  • Linear Regression (SimpleImputer + StandardScaler + OneHotEncoder)
  • Random Forest Regressor (fixed random_state=42, SimpleImputer + OneHotEncoder)
        │
        ▼
  Versioned Artifacts & Predictor Interface (artifacts.py, predictor.py)
  models/<source_type>/<model_name>/<version>/{model.joblib, metadata.json}
  models/<source_type>/<model_name>/latest.json
```

---

## 2. Strict Source Separation

AirPulse maintains complete isolation between:
- **`ground_observation` (`openaq`)**: physical sensor measurements.
- **`model_forecast` (`openmeteo_air_quality`)**: upstream numerical atmospheric forecast output.

These two `aq_source_type` classes are **never** pooled into a single training dataset, evaluation split, or artifact directory. Passing mixed rows into `prepare_forecasting_dataset(..., require_pre_filtered=True)` or feeding a `model_forecast` row into a `ground_observation` `PM25Predictor` (or vice versa) raises an explicit `SourceTypeError` or `SourceTypeMismatchError`.

---

## 3. Forecasting Models Implemented

1. **Persistence Baseline (`persistence`)**:
   - Implemented in `PersistenceForecastModel`.
   - Predicts `target_pm2_5_3h` using the latest available PM2.5 reading (`pm2_5_current`) at origin time `t`.
   - Provides the mandatory benchmark against which learned models are compared (`mae_delta_vs_persistence`, `rmse_delta_vs_persistence`).
2. **Linear Regression (`linear_regression`)**:
   - Scikit-learn `Pipeline` with median imputation + `StandardScaler` on numeric features and `OneHotEncoder(handle_unknown="ignore")` on `zone_id`.
   - Automatically skipped with an explicit note when training sample size is below minimum support (`max(min_linear_regression_rows, len(numeric_features))`) or target variance is zero.
3. **Random Forest Regressor (`random_forest`)**:
   - Scikit-learn `Pipeline` with median imputation on numeric features, `OneHotEncoder(handle_unknown="ignore")` on `zone_id`, and `RandomForestRegressor(n_estimators=100, max_depth=10, min_samples_leaf=3, random_state=42, n_jobs=1)`.
   - Kept deterministic with fixed random seeds and no expensive hyperparameter search for MVP reliability.

---

## 4. Feature Inputs

Models consume only non-target, non-future features selected dynamically from the training partition (`select_training_features`):
- **Categorical:** `zone_id`
- **Calendar (`Asia/Kolkata`):** `hour`, `day`, `month`, `weekday`, `is_weekend`
- **PM2.5 History:** `pm2_5_current`, available `pm2_5_lag_*h` (`1h, 2h, 3h, 6h, 12h`), and `pm2_5_rolling_mean_*h` (`3h, 6h, 12h`)
- **Weather Aligned at Origin `t` (`openmeteo_weather`):** available meteorological columns (`temperature_2m`, `relative_humidity_2m`, `wind_speed_10m`, `wind_direction_10m`, `surface_pressure`, `precipitation`)

Columns that are all-NaN in `train_df`, metadata/provenance columns, and all `target_*` columns are excluded automatically. Imputers, scalers, and encoders are fit exclusively on `train_df`.

---

## 5. Time-Based Evaluation & Leakage Prevention

- **Chronological Splitting Only:** `chronological_train_val_test_split` partitions sorted unique UTC timestamps chronologically (`~60% train / ~20% val / ~20% test`); random shuffling is never used.
- **Minimum 3-Hour Embargo:** Enforces `(val_start - train_end) >= embargo_hours` and `(test_start - val_end) >= embargo_hours` where `embargo_hours >= horizon_hours` (default `3h`), dropping intermediate timestamps whose `+3h` target windows overlap into the next split.
- **Metrics & R² Guard:** Computes `MAE`, `RMSE`, and `R²`. `R²` is withheld (`None`) whenever `sample_count < MIN_R2_SAMPLE_COUNT` (default `30`) or target variance is zero.
- **Dataset Sufficiency Guard:** When distinct observed hours `< MIN_SUFFICIENT_TRAINING_HOURS` (default `72h`) or partition sizes fail minimums, default training stops cleanly with `status="insufficient_data"` rather than reporting misleading accuracy numbers (`--allow-insufficient-data` exists only for experimental pipeline checks and flags saved metadata as `is_dataset_sufficient=False`).

---

## 6. Artifact Layout & Reusable Prediction Interface

Trained artifacts are stored under `MODEL_ARTIFACTS_DIR` (`models/`, gitignored):

```text
models/
  <source_type>/
    <model_name>/
      <version>/
        model.joblib
        metadata.json
      latest.json
```

`metadata.json` records `model_name`, `model_version`, `source_type`, `horizon_hours`, `training_timestamp_utc`, `data_time_range`, `split_summary`, `dataset_row_counts`, `feature_columns`, `model_config`, `is_dataset_sufficient`, `sufficiency_warnings`, and `evaluation_metrics`.

Applications (`FastAPI`, `Streamlit`, scheduled jobs) can load any saved artifact cleanly via `PM25Predictor.from_store(source_type=..., model_name=...)`, validate incoming feature dicts/DataFrames (`predict_one`, `predict_batch`), impute missing optional numeric features while rejecting missing required `zone_id` / `timestamp_utc` / `pm2_5_current` or source mismatches, and obtain structured `PredictionResult` objects with target UTC timestamp (`origin + 3h`).

---

## 7. Current Dataset Limitations

As verified during M5 audit (without altering collected data):
- **Saved Feature CSV (`pm25_3h_features.csv`, 692 rows):**
  - `ground_observation` (`openaq`): `212` rows, `184` eligible 3h target rows across `31` distinct timestamps and `9` zones (`whitefield` has `0` observations), with `97/184` eligible rows missing `pm2_5_lag_12h`.
  - `model_forecast` (`openmeteo_air_quality`): `480` rows, `450` eligible rows across `45` distinct timestamps and `10` zones.
- **Live Gold Database Snapshot (`--from-db` at M5 implementation):**
  - `ground_observation` (`openaq`): `250` rows, `221` eligible rows across `35` distinct timestamps (`9` zones).
  - `model_forecast` (`openmeteo_air_quality`): `480` rows, `450` eligible rows across `45` distinct timestamps (`10` zones).
- **Operational Impact:** Both source types currently fall below the `72h` minimum threshold (and `ground_observation` remains far below the recommended **14–30 days** for multi-day / weekday-weekend generalization). Consequently, real-world training metrics are intentionally withheld until ongoing automated collection accrues sufficient continuous history.

---

## 8. CLI Commands

### Train & Evaluate Models

```powershell
# Audit readiness and train models when history meets sufficiency thresholds (uses saved feature CSV)
.\venv\Scripts\python.exe scripts/train_models.py --source-type all

# Read directly from Gold database tables without modifying any files under data/gold
.\venv\Scripts\python.exe scripts/train_models.py --source-type ground_observation --from-db --no-save --json

# Enforce non-zero exit (code 2) if history is insufficient
.\venv\Scripts\python.exe scripts/train_models.py --source-type all --require-sufficient
```

### Generate Predictions

```powershell
# Predict 3 hours ahead using the latest saved artifact for a zone + source_type
.\venv\Scripts\python.exe scripts/predict_pm25.py --zone central_bengaluru --source-type ground_observation --model random_forest

# Predict from an inline JSON payload or file
.\venv\Scripts\python.exe scripts/predict_pm25.py --zone hebbal --source-type ground_observation --model persistence --features-json "{\"timestamp_utc\":\"2026-12-10T04:00:00Z\",\"pm2_5_current\":48.5}"
```
