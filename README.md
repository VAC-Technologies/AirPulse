# AirPulse

**Hyperlocal Air Quality and Urban Microclimate Forecasting Platform Using Automated Data Engineering and MLOps**

> *Predicting tomorrow's pollution risks, one neighbourhood at a time.*

---

## 1. Project Overview

**AirPulse** is a Data Engineering and MLOps platform designed to collect air quality and meteorological data for selected areas of Bengaluru, process it through a structured multi-layer data pipeline, and forecast particulate matter ($PM_{2.5}$) pollution levels using machine learning.

> **Current Project Status (Milestone 3 — Medallion Data Architecture & Database):**
> Milestones 0, 1, 2, and 3 are implemented: FastAPI `/health`, OpenAQ v3 & Open-Meteo API clients, automated 15-minute Bronze ingestion, and the Bronze → Silver → Gold Medallion pipeline backed by SQLAlchemy and Alembic (`PostgreSQL` for production, `SQLite` for local development/tests). ML training, MLflow tracking, drift monitoring, and the Streamlit dashboard remain planned for future milestones.

### Target Bengaluru Zones

AirPulse is designed to initially focus on ten target geographical zones across Bengaluru:

1. Hebbal
2. Yelahanka
3. Peenya
4. Rajajinagar
5. Vijayanagar
6. Central Bengaluru
7. Whitefield
8. Marathahalli
9. Silk Board
10. Electronic City

*Note: These represent target geographical zones for analysis and modelling. Live physical monitoring stations are not guaranteed to exist within every individual zone, and real-time data collection is not active in this milestone.*

---

## 2. Problem Statement

Urban air quality varies significantly across neighbourhoods due to differences in traffic density, industrial activity, construction, green cover, and local microclimate conditions such as wind speed, temperature, and humidity. City-wide averages often mask localized pollution spikes, making it difficult for residents and planners to anticipate short-term $PM_{2.5}$ risks at the neighbourhood level.

---

## 3. Project Objectives

AirPulse aims to deliver an end-to-end, reproducible data engineering and MLOps workflow that will progressively incorporate:

- Automated API-based air quality and weather data ingestion.
- Medallion data architecture (**Bronze**, **Silver**, and **Gold** layers).
- Automated data cleaning, schema checks, and validation.
- Relational persistence with PostgreSQL.
- Zone-level $PM_{2.5}$ forecasting models.
- Experiment tracking and model versioning with MLflow.
- Data drift and model performance monitoring.
- Controlled model retraining workflows.
- A FastAPI backend serving predictions and system metrics.
- A Streamlit dashboard for visualization and exploration.
- Containerized cloud deployment.

---

## 4. Technology Stack

### Current Foundation (Milestones 0–3)

- **Language:** Python 3.10+
- **Backend Framework:** FastAPI
- **ASGI Server:** Uvicorn (`uvicorn[standard]`)
- **HTTP Client:** HTTPX
- **Data Validation & Schemas:** Pydantic (included with FastAPI)
- **Database & Migrations:** SQLAlchemy 2.0, Alembic, `psycopg[binary]` (PostgreSQL + SQLite)
- **Timezone Data:** `tzdata` (IANA `Asia/Kolkata` support across platforms)
- **Configuration:** `python-dotenv` (environment variables)
- **Testing:** Pytest & HTTPX (`fastapi.testclient.TestClient`, `httpx.MockTransport`)
- **Version Control:** Git & GitHub

### Planned Future Stack (Upcoming Milestones)

- **Data Processing & ML:** Pandas, Scikit-learn
- **Experiment Tracking:** MLflow
- **Monitoring & Drift Detection:** Evidently
- **Frontend Dashboard:** Streamlit
- **Containerization & Deployment:** Docker & Cloud Hosting

---

## 5. High-Level Architecture Overview (Planned)

AirPulse follows a modular separation between data engineering, ML lifecycle management, serving, and presentation:

```text
External APIs (Air Quality & Weather)  [Planned]
        │
        ▼
┌──────────────────────────────┐
│  Ingestion Layer             │  Automated scheduled collection
└──────────────────────────────┘
        │
        ▼
┌──────────────────────────────┐
│  Medallion Data Lake         │  Bronze (raw) ─▶ Silver (cleaned) ─▶ Gold (features)
└──────────────────────────────┘
        │
        ├──────────────────────┐
        ▼                      ▼
┌──────────────┐      ┌──────────────────────┐
│  PostgreSQL  │      │  ML Training &       │
│  Database    │      │  MLflow Tracking     │
└──────────────┘      └──────────────────────┘
        │                      │
        │                      ▼
        │             ┌──────────────────────┐
        │             │  Drift Monitoring &  │
        │             │  Controlled Retrain  │
        │             └──────────────────────┘
        ▼                      │
┌──────────────────────────────┴─────────────┐
│  FastAPI Backend (Active in M0: /health)   │
└────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────┐
│  Streamlit Dashboard         │  [Planned]
└──────────────────────────────┘
```

---

## 6. Project Directory Structure

```text
AirPulse/
│
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py                              # FastAPI application entrypoint and /health endpoint
│   │   ├── config/
│   │   │   ├── __init__.py                      # Environment-based configuration loader
│   │   │   └── zones.py                         # Centralized 10-zone Bengaluru configuration
│   │   ├── api/                                 # API route modules (future milestones)
│   │   ├── ingestion/
│   │   │   ├── __init__.py
│   │   │   ├── bronze_storage.py                # Atomic raw Bronze persistence & dedup state
│   │   │   ├── coverage.py                      # Haversine-based OpenAQ station coverage audit
│   │   │   ├── data_source_service.py           # Unified M1 data source service facade
│   │   │   ├── http_client.py                   # Shared HTTPX GET, timeout, error, and timestamp helpers
│   │   │   ├── openaq_client.py                 # OpenAQ API v3 client
│   │   │   ├── openmeteo_air_quality_client.py  # Open-Meteo Air Quality Forecast API client
│   │   │   ├── openmeteo_common.py              # Shared Open-Meteo hourly normalization helpers
│   │   │   ├── openmeteo_weather_client.py      # Open-Meteo Weather Forecast API client
│   │   │   ├── orchestrator.py                  # M2 independent provider & incremental ingestion orchestrator
│   │   │   ├── retry.py                         # Exponential backoff retries & secret redaction
│   │   │   ├── scheduler.py                     # Overlap-safe 15-minute local ingestion scheduler
│   │   │   └── schemas.py                       # Normalized schemas & M2 execution summaries
│   │   ├── database/
│   │   │   ├── __init__.py
│   │   │   ├── connection.py                    # SQLAlchemy engine, URL normalization & session scope
│   │   │   ├── models.py                        # Silver, Gold & Medallion audit ORM tables
│   │   │   ├── repositories.py                  # Dialect-aware idempotent upserts (SQLite/PostgreSQL)
│   │   │   └── migrations/                      # Alembic migration scripts & environment
│   │   ├── medallion/
│   │   │   ├── __init__.py
│   │   │   ├── bronze_reader.py                 # Immutable Bronze JSON envelope reader
│   │   │   ├── gold_aggregator.py               # Hourly AQ, weather & daily zone summary builder
│   │   │   ├── pipeline.py                      # End-to-end Bronze -> Silver -> Gold orchestrator
│   │   │   ├── silver_processor.py              # Bronze -> Silver transformer & rejected quarantine
│   │   │   └── validation.py                    # Parameter/unit normalization, UTC conversion & bounds
│   │   ├── pipelines/                           # Legacy placeholder package
│   │   ├── models/                              # ML model training & inference (future milestones)
│   │   └── monitoring/                          # Data drift & model monitoring (future milestones)
│   │
│   └── tests/
│       ├── __init__.py
│       ├── test_bronze_reader.py                # Bronze discovery, ordering & malformed JSON tests
│       ├── test_bronze_storage.py               # Bronze storage layout, atomic writes & dedup tests
│       ├── test_coverage.py                     # Haversine & coverage audit tests
│       ├── test_database.py                     # DB URL normalization, Alembic & constraint tests
│       ├── test_gold_aggregator.py              # Gold separation, missing-only & idempotency tests
│       ├── test_health.py                       # M0 backend import and /health tests
│       ├── test_medallion_pipeline.py           # End-to-end M3 pipeline & CLI tests
│       ├── test_openaq_client.py                # Mocked OpenAQ v3 client tests
│       ├── test_openmeteo_air_quality_client.py # Mocked Open-Meteo air-quality client tests
│       ├── test_openmeteo_weather_client.py     # Mocked Open-Meteo weather client tests
│       ├── test_retry_and_orchestrator.py       # Retry, incremental OpenAQ & orchestration tests
│       ├── test_scheduler_and_cli.py            # Scheduler interval, overlap, shutdown & CLI tests
│       ├── test_silver_processor.py             # Silver normalization, provenance & rejection tests
│       └── test_zones.py                        # Bengaluru zone configuration tests
│
├── frontend/                # Streamlit UI (future milestones)
├── data/
│   ├── bronze/              # Raw ingested JSON batches partitioned by source/YYYY/MM/DD (ignored by Git)
│   ├── silver/              # Local folder retained (Silver records stored in DB, ignored by Git)
│   └── gold/                # Local folder retained (Gold aggregates stored in DB, ignored by Git)
├── docs/                    # Project documentation and architecture notes
├── scripts/
│   ├── run_ingestion.py     # M2 CLI runner (single cycle or scheduled Bronze ingestion)
│   ├── run_medallion.py     # M3 CLI runner (Bronze -> Silver -> Gold Medallion pipeline)
│   └── test_data_sources.py # Manual M1 API connectivity verification script
├── models/                  # Saved model artifacts (ignored by Git)
├── docker/                  # Dockerfiles and compose configs (future milestones)
│
├── alembic.ini              # Alembic migration configuration
├── .env.example             # Sample environment variable configuration
├── .gitignore               # Git exclusion rules
├── LICENSE                  # MIT License
├── README.md                # Project documentation
└── requirements.txt         # Project Python dependencies
```

---

## 7. Installation and Local Setup

### Prerequisites

- Python **3.10+**
- Git

### Step 1: Clone the Repository

```powershell
git clone https://github.com/VAC-Technologies/AirPulse.git
cd AirPulse
```

### Step 2: Create and Activate a Virtual Environment

On Windows (PowerShell):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

On macOS / Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```powershell
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables (Optional for Local Defaults)

Copy `.env.example` to `.env` if you want to customize local settings (do not commit `.env` to Git):

```powershell
Copy-Item .env.example .env
```

Default values defined in `backend/app/config/__init__.py` (`APP_NAME=AirPulse`, `APP_ENV=development`, `DATABASE_URL=sqlite:///./airpulse.db`) allow the backend to start locally without a `.env` file.

### Environment Variables & API Key Setup (Milestone 1)

`.env.example` defines the full configuration surface:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `APP_NAME` | `AirPulse` | Application name reported by `/health` |
| `APP_ENV` | `development` | Runtime environment name |
| `DATABASE_URL` | `sqlite:///./airpulse.db` | Placeholder database URL for future milestones |
| `OPENAQ_API_KEY` | `your_openaq_api_key_here` | OpenAQ API v3 key sent via the `X-API-Key` header |
| `OPENAQ_BASE_URL` | `https://api.openaq.org/v3` | OpenAQ v3 base URL |
| `OPENMETEO_WEATHER_BASE_URL` | `https://api.open-meteo.com/v1` | Open-Meteo Weather Forecast API base URL |
| `OPENMETEO_AIR_QUALITY_BASE_URL` | `https://air-quality-api.open-meteo.com/v1` | Open-Meteo Air Quality API base URL |

- **OpenAQ API Key:** Register for a free OpenAQ account at [docs.openaq.org](https://docs.openaq.org/using-the-api/api-key), generate an API key, and place it in your local `.env` file (`OPENAQ_API_KEY=...`). Never commit `.env` to Git. If `OPENAQ_API_KEY` is omitted or left as the placeholder, the FastAPI backend and automated tests continue to work; OpenAQ calls cleanly report `missing_api_key` and coverage remains `unverified`.
- **Open-Meteo:** Standard public endpoints require **no API key** for ordinary non-commercial usage.

---

## 8. Running the FastAPI Backend

Start the development server from the project root directory:

```powershell
uvicorn backend.app.main:app --reload
```

Once running, verify the available endpoints:

- **Health Check:** [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
- **Interactive API Docs (Swagger UI):** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

Expected response from `GET /health`:

```json
{
  "status": "healthy",
  "application": "AirPulse",
  "version": "0.1.0"
}
```

---

## 9. Running Automated Tests

Execute the test suite from the project root directory:

```powershell
python -m pytest backend/tests -v
```

---

## 10. Data Source Integration (Milestone 1)

Milestone 1 connects AirPulse to its upstream air-quality and meteorological data providers through reusable, tested clients in `backend/app/ingestion/`.

### 10.1 OpenAQ API v3 Integration (`openaq_client.py`)

- Uses **OpenAQ API v3** exclusively (`https://api.openaq.org/v3`) with the `X-API-Key` request header.
- Supports bounded paginated queries for:
  - Bounding-box station discovery (`GET /v3/locations?bbox=...`)
  - Location metadata (`GET /v3/locations/{locations_id}`)
  - Location sensors (`GET /v3/locations/{locations_id}/sensors`)
  - Latest station snapshot (`GET /v3/locations/{locations_id}/latest`)
  - Time-windowed individual sensor measurements (`GET /v3/sensors/{sensors_id}/measurements`)
- **Data Integrity Note:** The `/latest` endpoint only provides the most recent snapshot per sensor and is not guaranteed to capture every newly ingested record because measurements can arrive out of order. Future incremental pipelines will query `/sensors/{id}/measurements` using overlapping time windows and timestamp deduplication.

### 10.2 Open-Meteo Weather Integration (`openmeteo_weather_client.py`)

- Queries `https://api.open-meteo.com/v1/forecast` using configured zone coordinates (`Asia/Kolkata` timezone).
- Requests hourly meteorological variables: `temperature_2m`, `relative_humidity_2m`, `wind_speed_10m`, `wind_direction_10m`, `surface_pressure`, and `precipitation`.

### 10.3 Open-Meteo Air Quality Integration (`openmeteo_air_quality_client.py`)

- Queries `https://air-quality-api.open-meteo.com/v1/air-quality` using configured zone coordinates.
- Requests hourly variables: `pm2_5`, `pm10`, `nitrogen_dioxide`, `sulphur_dioxide`, `ozone`, `carbon_monoxide`, `european_aqi`, and `us_aqi`.

### 10.4 Observed vs. Model-Generated Data & Refresh Cadence

- All normalized responses (`backend/app/ingestion/schemas.py`) explicitly tag each record with `DataClassification`:
  - `ground_observation` — physical station readings from OpenAQ.
  - `model_forecast` — numerical weather and air-quality forecast/reanalysis outputs from Open-Meteo (NOT direct ground observations).
  - `missing_data` — provider `null` values preserved as `None` (never replaced with fabricated values).
  - `api_failure` — failed or unconfigured API calls.
- **Measurement Freshness:** Upstream monitoring networks and numerical models refresh on independent schedules (e.g., hourly or irregular station reporting). Future API polling frequency must not be confused with actual physical measurement freshness.

### 10.5 Bengaluru Target Zones & Station Coverage Audit (`coverage.py`)

- All ten target zones are defined once in `backend/app/config/zones.py` with approximate WGS84 reference points (`Asia/Kolkata`). These are **not** claimed to be monitoring station coordinates.
- `audit_bengaluru_coverage()` queries OpenAQ within a padded Bengaluru bounding box, computes Haversine distances from each zone reference point to discovered stations, and reports one of four distinct statuses:
  - `station_within_radius` — at least one station lies within the configurable `search_radius_km` (default `10.0` km).
  - `station_outside_radius` — stations exist in the wider Bengaluru area, but the nearest is farther than `search_radius_km` (not automatically assigned as local zone coverage).
  - `no_station_found` — OpenAQ returned zero geocoded stations in the search area.
  - `unverified` — OpenAQ was unavailable or `OPENAQ_API_KEY` was missing (API failure is never treated as proof that no station exists).

### 10.6 Manual API Connectivity Verification

Run the standalone connectivity script from the project root (tests a single zone first by default):

```powershell
python scripts/test_data_sources.py
```

To also run the 10-zone Bengaluru OpenAQ coverage audit (requires `OPENAQ_API_KEY` in `.env`):

```powershell
python scripts/test_data_sources.py --zone central_bengaluru --audit-coverage
```

### 10.7 Current M1/M2 Boundaries

- Raw ingested payloads are stored only in the Bronze JSON layer (`data/bronze/`); Silver/Gold transformations, PostgreSQL persistence, ML training, drift monitoring, and the Streamlit UI belong to subsequent milestones.
- Importing the FastAPI app (`backend.app.main`) does **not** start the ingestion scheduler automatically; scheduling is launched explicitly via `scripts/run_ingestion.py --schedule`.
- OpenAQ station discovery and measurements require a valid `OPENAQ_API_KEY` and unimpeded HTTPS access to `api.openaq.org`.

---

## 11. Automated Data Ingestion (Milestone 2)

Milestone 2 introduces automated, fault-isolated Bronze ingestion across all ten Bengaluru target zones (`backend/app/ingestion/orchestrator.py`, `bronze_storage.py`, `retry.py`, `scheduler.py`).

### 11.1 M2 Architecture

- **Independent Provider Tasks:** `IngestionOrchestrator` runs `openaq`, `openmeteo_weather`, and `openmeteo_air_quality` independently. A failure or missing API key in one provider (or one zone) does not block the remaining providers or zones.
- **Incremental OpenAQ Ingestion:** Queries OpenAQ `/v3/locations` to map stations within `OPENAQ_COVERAGE_RADIUS_KM` (`10.0` km default), then queries `/v3/sensors/{id}/measurements` over `[last_watermark - INGESTION_OVERLAP_MINUTES, now]` (default `60` minutes overlap, or `24` hours initial lookback). Deterministic SHA-256 deduplication keys prevent duplicate records across overlapping windows without fabricating missing observations.
- **Ground Observations vs. Model Forecasts:** OpenAQ sensor records remain classified as `ground_observation`, whereas Open-Meteo weather and air-quality hourly series are preserved separately as `model_forecast`.

### 11.2 Raw Bronze Storage Structure

Raw provider payloads and sanitized request metadata are written atomically (`.tmp_*` + `os.replace`) under `BRONZE_DATA_DIR` (`data/bronze/`):

```text
data/bronze/
├── openaq/
│   └── YYYY/MM/DD/<zone_id>_<timestamp>_<run_id>_s<sensor_id>_<nonce>.json
├── openmeteo_weather/
│   └── YYYY/MM/DD/<zone_id>_<timestamp>_<run_id>_<nonce>.json
├── openmeteo_air_quality/
│   └── YYYY/MM/DD/<zone_id>_<timestamp>_<run_id>_<nonce>.json
└── _state/
    └── ingestion_state.json   # Per-sensor watermarks & seen dedup keys
```

Previous runs are never overwritten, corrupted JSON or state files are handled safely without crashing, and API secrets/headers are redacted before persistence or logging.

### 11.3 Configuration & 15-Minute Scheduler Interval

Configure M2 behavior in `.env` (see `.env.example`):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `INGESTION_INTERVAL_MINUTES` | `15` | Scheduler repeat interval in minutes |
| `INGESTION_OVERLAP_MINUTES` | `60` | OpenAQ incremental overlap window in minutes |
| `INGESTION_LOOKBACK_HOURS` | `24` | Initial OpenAQ lookback when no sensor watermark exists |
| `INGESTION_MAX_RETRIES` | `3` | Retry attempts on transient network/5xx/429 errors |
| `INGESTION_RETRY_BACKOFF_SECONDS` | `1.0` | Exponential backoff base delay (`base * 2^attempt`) |
| `BRONZE_DATA_DIR` | `data/bronze` | Root directory for raw Bronze JSON storage |
| `OPENAQ_COVERAGE_RADIUS_KM` | `10.0` | Maximum distance (km) to associate a station with a zone |

### 11.4 Running One Ingestion Cycle & Starting the Scheduler

Run a single cycle across all 3 providers and all 10 Bengaluru zones:

```powershell
python scripts/run_ingestion.py --once
```

Run a selected source and/or zone for a single cycle:

```powershell
python scripts/run_ingestion.py --source openmeteo_weather --zone central_bengaluru --once
```

Start the local repeated scheduler (defaults to `INGESTION_INTERVAL_MINUTES=15`, prevents overlapping cycles, and shuts down gracefully on `Ctrl+C` / `SIGTERM`):

```powershell
python scripts/run_ingestion.py --schedule
```

Override the interval from the CLI if needed:

```powershell
python scripts/run_ingestion.py --schedule --interval-minutes 15
```

### 11.5 Logging, Retries & Known API Limitations

- Every run generates a unique `run_id` and records `start`/`completion` timestamps, duration, `status` (`success`, `partial_success`, `failed`), `records_fetched`, `records_written`, `duplicates_skipped`, and sanitized `error`/`limitations`.
- Transient network errors, timeouts, HTTP `429`, and HTTP `5xx` responses are retried with exponential backoff; non-retryable failures (`missing_api_key`, `401`/`403`/`404`) fail fast without leaking secrets.
- **Public API Limitations:** Upstream station coverage is uneven across Bengaluru (zones without a station within the configured radius do not get fabricated OpenAQ values), sensor queries are capped at 10 pages (`1000` records) per window, and upstream station reporting frequency is independent of the 15-minute polling interval.

---

## 12. Medallion Data Architecture & Database (Milestone 3)

Milestone 3 implements the **Bronze → Silver → Gold** pipeline backed by SQLAlchemy and Alembic (`backend/app/database/`, `backend/app/medallion/`).

### 12.1 Layer Responsibilities

- **Bronze (`data/bronze/`):** Immutable raw JSON envelopes produced by M2 (`run_id`, `source`, `zone_id`, `ingestion_timestamp`, `request_metadata`, `raw_response`). Never modified during M3 processing.
- **Silver (`silver_measurements`, `silver_rejected_records`):**
  - Reads Bronze envelopes chronologically (excluding `_state/` and `.tmp_*` files) and handles malformed JSON files safely.
  - Standardizes parameter names (e.g., `pm25` → `pm2_5`, `no2` → `nitrogen_dioxide`) and units (`µg/m³`/`μg/m³` → `ug/m3`, `°C` → `degC`), converts timestamps to UTC (`observed_at_utc`) while keeping `original_timestamp` and `ingestion_timestamp_utc`, and preserves full station/sensor/file provenance.
  - Preserves `ground_observation` (`openaq`) and `model_forecast` (`openmeteo_*`) strictly separate, preserves `null` measurements explicitly (`is_missing=True`, never imputed), and quarantines invalid rows in `silver_rejected_records` idempotently.
  - Uses deterministic `record_key` upserts: identical duplicate deliveries are ignored; revised Open-Meteo forecasts update when a newer `ingestion_timestamp_utc` arrives, and ground observations update only when a newer ingestion provides a corrected value, unit, or missingness state.
- **Gold (`gold_hourly_air_quality`, `gold_hourly_weather`, `gold_zone_summaries`):**
  - Computes hourly air-quality averages/min/max/counts, hourly weather aggregates, and daily zone summaries.
  - Groups strictly by `(zone_id, hour/date, parameter, unit, source, source_type)` so incompatible units or ground vs. model values are never mixed. Missing-only periods retain `avg_value=None` (`data_quality_flag="missing_only"`), and `expected_count` / `completeness_ratio` are left `None` when sampling cadence cannot be established (e.g., OpenAQ ground stations).
- **Audit (`medallion_runs`):** Records every run's status, file counts, Silver insert/update/skip/reject counts, and Gold upsert counts.

### 12.2 Database Configuration & Alembic Migrations

Configure `DATABASE_URL` in `.env`:
- Local SQLite default: `DATABASE_URL=sqlite:///./airpulse.db`
- PostgreSQL production format: `DATABASE_URL=postgresql+psycopg://username:password@localhost:5432/airpulse` (`postgresql://` and `postgres://` URLs are automatically normalized to `postgresql+psycopg://`).

Apply schema migrations using Alembic:

```powershell
alembic upgrade head
```

### 12.3 Running the Medallion Pipeline

Run full Bronze → Silver → Gold processing (with `--init-db` for first-time local SQLite use if Alembic has not been run yet):

```powershell
python scripts/run_medallion.py --init-db
```

Process only a specific source or skip a stage:

```powershell
python scripts/run_medallion.py --source openmeteo_weather
python scripts/run_medallion.py --skip-silver
```

The Medallion pipeline never starts automatically when importing FastAPI (`backend.app.main`).

### 12.4 Known M3 Limitations

- Gold aggregations currently recompute from Silver rows matching the selected source filter; incremental window-only Gold partitioning can be added in later milestones if dataset volume grows large.
- Local automated tests run against isolated SQLite databases (`tmp_path`); live PostgreSQL connectivity was not executed in CI/local tests unless a PostgreSQL instance is configured in `DATABASE_URL`.

---

## 13. Planned Development Milestones

| Milestone | Scope | Status |
| :--- | :--- | :--- |
| **M0** | Project foundation, folder structure, FastAPI `/health`, config, tests, and Git setup | Completed |
| **M1** | OpenAQ v3 & Open-Meteo API clients, Bengaluru zones, schemas, coverage audit, and mocked tests | Completed |
| **M2** | Automated Bronze ingestion, incremental OpenAQ overlap/dedup, retries, and 15-minute scheduler | Completed |
| **M3** | Medallion Bronze → Silver → Gold pipeline, SQLAlchemy models, and Alembic migrations | Completed |
| **M4** | Baseline & tuned $PM_{2.5}$ forecasting models with MLflow tracking | Planned |
| **M5** | Drift detection, performance monitoring, and controlled retraining | Planned |
| **M6** | Prediction API endpoints, interactive Streamlit dashboard, Docker & cloud deployment | Planned |

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
