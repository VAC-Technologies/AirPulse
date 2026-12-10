# AirPulse Milestone 8 — FastAPI Integration

## 1. Architecture Overview

Milestone 8 exposes AirPulse's existing forecasting (`PM25Predictor`, `FeatureEngineeringPipeline`), model registry (`ModelArtifactStore`), monitoring (`ModelMonitoringService`), and Gold coverage queries through modular FastAPI routers and Pydantic v2 schemas without duplicating business logic or interfering with background ingestion/Medallion schedulers.

```text
backend/app/
  main.py                  # create_app(), CORS, OpenAPI tags, /health, lifespan cleanup
  api/
    dependencies.py        # Request-scoped DB session, Settings, store/service DI, validators
    errors.py              # Uniform ErrorResponse envelope + 400/404/422/503/500 handlers
    schemas.py             # Typed Pydantic v2 request/response schemas & examples
    routers/
      health.py            # GET /api/v1/health (verified DB, artifact, & monitoring checks)
      forecast.py          # GET /api/v1/forecast/{zone}, POST /api/v1/forecast
      models.py            # GET /api/v1/models, /{source_type}, /{source_type}/{model_name}
      monitoring.py        # GET /api/v1/monitoring/latest, /latest/{source_type}, /history
      data.py              # GET /api/v1/zones, /api/v1/data/coverage
```

---

## 2. Endpoints Implemented

| Method | Path | Tag | Purpose |
|---|---|---|---|
| `GET` | `/health` | Health | Liveness check (`status`, `application`, `version`). |
| `GET` | `/api/v1/health` | Health | Verified component health (`database`, `model_artifacts`, `monitoring_reports`). |
| `GET` | `/api/v1/forecast/{zone}` | Forecasting | Generate `+3h` forecast from latest Gold features for `(zone, source_type, model_name)`. |
| `POST` | `/api/v1/forecast` | Forecasting | Generate `+3h` forecast from supplied JSON features or Gold fallback. |
| `GET` | `/api/v1/models` | Models | Model inventories separated cleanly by `ground_observation` and `model_forecast`. |
| `GET` | `/api/v1/models/{source_type}` | Models | Artifact health, loadability, and eligibility for one `source_type`. |
| `GET` | `/api/v1/models/{source_type}/{model_name}` | Models | Detailed artifact metadata, features, and evaluation sufficiency. |
| `GET` | `/api/v1/monitoring/latest` | Monitoring | Latest saved M7 monitoring reports across source types (read-only JSON read). |
| `GET` | `/api/v1/monitoring/latest/{source_type}` | Monitoring | Latest saved M7 monitoring report for one `source_type`. |
| `GET` | `/api/v1/monitoring/history` | Monitoring | List recent saved M7 monitoring snapshots (`limit`, optional `source_type`). |
| `GET` | `/api/v1/zones` | Data | List 10 Bengaluru target zones with approximate reference centroid caveat. |
| `GET` | `/api/v1/data/coverage` | Data | SQL-aggregated Gold PM2.5 & weather coverage per zone and `source_type`. |

---

## 3. Request & Response Examples

### Request: `POST /api/v1/forecast`
```json
{
  "zone_id": "central_bengaluru",
  "source_type": "ground_observation",
  "model_name": "random_forest",
  "model_version": "latest",
  "horizon_hours": 3,
  "features": {
    "timestamp_utc": "2026-12-10T12:00:00Z",
    "pm2_5_current": 48.2,
    "temperature_2m": 25.1,
    "relative_humidity_2m": 58.0,
    "wind_speed_10m": 3.2
  }
}
```

### Error Envelope Example (`404 model_artifact_not_found`)
```json
{
  "error": {
    "code": "model_artifact_not_found",
    "message": "No trained artifacts found for source_type='ground_observation', model_name='random_forest' under 'models'.",
    "status_code": 404,
    "details": {}
  }
}
```

---

## 4. Error Status Codes

- `200`: Request succeeded.
- `400`: Invalid zone (`invalid_zone`), invalid `source_type` (`invalid_source_type`), invalid model name (`invalid_model_name`), unsupported horizon (`unsupported_horizon`), conflicting payload `zone_id`/`aq_source_type`, or missing required `pm2_5_current` (`invalid_forecast_input`).
- `404`: Requested model artifact (`model_artifact_not_found`) or monitoring report (`monitoring_report_not_found`) does not exist.
- `422`: Request schema validation failed (`validation_error`).
- `503`: Database unavailable/uninitialized (`database_uninitialized`, `database_unavailable`), insufficient Gold rows (`insufficient_data`), or unloadable/corrupt artifact (`model_artifact_load_error`).
- `500`: Unexpected internal error (`internal_server_error`, never leaking stack traces or `.env` secrets).

---

## 5. Running Locally, Swagger / ReDoc & CORS

Configure allowed dashboard/frontend origins via `.env`:
```env
API_CORS_ORIGINS=http://localhost:8501,http://127.0.0.1:8501,http://localhost:3000,http://127.0.0.1:3000
```

Start the FastAPI server from project root:
```powershell
.\venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

OpenAPI interactive documentation URLs:
- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`
- OpenAPI Schema JSON: `http://127.0.0.1:8000/openapi.json`

Run all backend tests:
```powershell
.\venv\Scripts\python.exe -m pytest backend/tests -v
```

---

## 6. Integration Contracts for Streamlit (M9)

- Streamlit should read `GET /api/v1/health`, `GET /api/v1/zones`, `GET /api/v1/data/coverage`, `GET /api/v1/models`, `GET /api/v1/monitoring/latest`, and `GET /api/v1/forecast/{zone}?source_type=...`.
- Always display `ground_observation` and `model_forecast` metrics side-by-side without merging them, surface `production_eligible` (`false` when real history `< 72h`), and render `warnings` transparently whenever an artifact is unvalidated or missing.
