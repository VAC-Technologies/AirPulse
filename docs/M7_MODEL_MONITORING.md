# AirPulse Milestone 7 — Model Monitoring

## 1. Architecture Overview

Milestone 7 (`backend/app/monitoring/`, `scripts/run_monitoring.py`) adds a reusable, source-isolated monitoring layer covering input quality, statistical covariate drift, prediction output health, saved model artifact health, data sufficiency, and persisted monitoring history.

```text
M4 Feature Dataset (CSV or read-only Gold DB)
  + Saved M5 Artifacts (models/)
  + Recorded Prediction Logs (optional JSONL)
        │
        ▼ (per isolated source_type: ground_observation | model_forecast)
ModelMonitoringService (backend/app/monitoring/service.py)
  ├─ Data Quality Audit     (data_quality.py)
  ├─ Sufficiency Guard      (service.py — >= 72h threshold)
  ├─ PSI Feature Drift      (drift.py — covariate shift only)
  ├─ Prediction Health      (prediction_monitor.py)
  └─ Model Artifact Health  (model_health.py — readiness & compatibility)
        │
        ▼
Structured JSON + Markdown Reports (MODEL_MONITORING_DIR)
```

---

## 2. Monitoring Methodology & Thresholds

### Strict Source Separation
`ground_observation` (`openaq`) and `model_forecast` (`openmeteo_air_quality`) are audited independently in separate reports and never pooled into shared distributions, prediction summaries, or artifact checks.

### Data Quality (`data_quality.py`)
Audits without silently dropping invalid records:
- Missing required columns (`zone_id`, `timestamp_utc`, `aq_source`, `aq_source_type`, `pm2_5_current`).
- Missing values and null percentages across all feature and target columns.
- Duplicate `(zone_id, timestamp_utc, aq_source)` rows and invalid timestamps.
- Negative or non-finite PM2.5 observations, conflicting `aq_unit`s, and physical range bounds (`temperature_2m` `[-20, 60]`, `relative_humidity_2m` `[0, 100]`, `wind_direction_10m` `[0, 360]`, etc.).
- Per-zone coverage across all 10 configured Bengaluru zones (`ZONES_BY_ID`), highlighting uncovered zones.
- Observation freshness against `MONITORING_STALENESS_HOURS` (default `6.0h`).

### Feature Distribution Drift (`drift.py`)
- Computes **Population Stability Index (PSI)** using reference quantile bins (`num_bins=10`, epsilon smoothing `1e-6`), plus mean/std shifts (`abs_mean_shift`, `relative_mean_shift_pct`).
- **Thresholds:**
  - `PSI < 0.1` (`MONITORING_DRIFT_PSI_WARNING`): `no_drift`
  - `0.1 <= PSI < 0.25`: `moderate_drift`
  - `PSI >= 0.25` (`MONITORING_DRIFT_PSI_CRITICAL`): `significant_drift`
- **Minimum Sample Guard:** Withholds drift detection (`status="insufficient_data"`, `drift_detected=None`) when `reference_rows < 30` (`MONITORING_MIN_DRIFT_REF_SAMPLES`), `current_rows < 20` (`MONITORING_MIN_DRIFT_CURR_SAMPLES`), either window spans `< 24` distinct hours (preventing intra-diurnal false alarms across short multi-zone histories), or when a feature has constant variance (`not_applicable`).
- **Conceptual Boundary:** Covariate drift measures input shift only; it never claims model accuracy degradation without sufficient labeled ground-truth targets.

### Prediction Monitoring (`prediction_monitor.py`)
- Monitors logged or supplied predictions (`count`, `mean`, `median`, `min`, `max`, `std`, invalid/negative count, per-zone and per-model breakdown, optional PSI shift).
- Reads `predictions_<source_type>.jsonl` when present; returns `status="no_predictions"` cleanly rather than fabricating synthetic history.

### Model & Artifact Health (`model_health.py`)
- Inspects `ModelArtifactStore` (`persistence`, `linear_regression`, `random_forest`) for availability, JSON metadata validity, `joblib` loadability, `source_type` match, and feature compatibility.
- **Production Eligibility Guard:** An artifact that exists and loads cleanly is **not** marked production-eligible if `is_dataset_sufficient` is `False` or valid test-set ground-truth evaluation metrics are absent (`status="unvalidated_artifact"`, `production_eligible=False`).
- `degradation_status` reports `undetermined_insufficient_ground_truth` unless valid ground-truth evaluation exists.

---

## 3. Dataset Sufficiency & Known Limitations

- The required historical sufficiency threshold is **72 distinct hours** (`FORECAST_MIN_SUFFICIENT_HOURS=72`, with 14–30 days recommended for multi-week forecasting).
- While real collection history remains below `72h`, monitoring reports intentionally record `insufficient_data` / `insufficient_ground_truth_history`, withhold unreliable accuracy claims, and keep `production_eligible_count=0`.
- Uncovered OpenAQ zones (e.g., `whitefield` when no active PM2.5 station exists within 10 km) are flagged transparently in `uncovered_zones` and `zones`.

---

## 4. CLI Commands & Output Locations

Reports are persisted atomically under `MODEL_MONITORING_DIR` (`data/gold/monitoring/model_monitoring/`, ignored by `.gitignore`) as `model_monitoring_<source_type>_<timestamp>.{json,md}`.

```powershell
# Monitor both ground_observation and model_forecast independently (saved CSV input)
.\venv\Scripts\python.exe scripts/run_monitoring.py

# Monitor read-only directly from live Gold DB tables and output JSON
.\venv\Scripts\python.exe scripts/run_monitoring.py --source-type ground_observation --from-db --json

# Run without saving report files
.\venv\Scripts\python.exe scripts/run_monitoring.py --from-db --no-save

# Inspect saved monitoring history and latest snapshot
.\venv\Scripts\python.exe scripts/run_monitoring.py --history --limit 10
.\venv\Scripts\python.exe scripts/run_monitoring.py --latest --source-type ground_observation --json
```

---

## 5. Integration Roadmap (M8 / M9)

- **M8 (FastAPI Serving):** `ModelMonitoringService.load_latest_report(source_type=...)` and `list_monitoring_reports(...)` provide pre-serialized JSON payloads ready for `/monitoring/*` API endpoints, while `record_prediction_events(...)` captures live `/predict` outputs cleanly per `source_type`.
- **M9 (Streamlit Dashboard):** Dashboard views can consume the structured `data_quality`, `drift.feature_reports`, `prediction_health`, `model_health`, `data_sufficiency`, and per-zone dictionaries directly without recomputing checks in the UI.
