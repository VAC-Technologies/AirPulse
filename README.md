# AirPulse

**Hyperlocal Air Quality and Urban Microclimate Forecasting Platform Using Automated Data Engineering and MLOps**

> *Predicting tomorrow's pollution risks, one neighbourhood at a time.*

---

## 1. Project Overview

**AirPulse** is a Data Engineering and MLOps platform designed to collect air quality and meteorological data for selected areas of Bengaluru, process it through a structured multi-layer data pipeline, and forecast particulate matter ($PM_{2.5}$) pollution levels using machine learning.

> **Current Project Status (Milestone 9 — Streamlit Dashboard Implemented; Data Collection Ongoing):**
> Milestones 0–9 are implemented: dark-theme Streamlit analytics dashboard (`frontend/app.py`, [docs/M9_STREAMLIT_DASHBOARD.md](docs/M9_STREAMLIT_DASHBOARD.md)), FastAPI v1 REST API (`backend/app/main.py`, `backend/app/api/`), OpenAQ v3 & Open-Meteo clients, Bronze → Silver → Gold database pipeline, Gold EDA, 3h $PM_{2.5}$ features, M5 forecasting MVP, local MLflow tracking, and M7 model monitoring. Automated collection continues accruing multi-week history before final ground-observation model benchmarking; Docker & deployment remain planned.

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

### Current Foundation (Milestones 0–4)

- **Language:** Python 3.10+
- **Backend Framework:** FastAPI
- **ASGI Server:** Uvicorn (`uvicorn[standard]`)
- **HTTP Client:** HTTPX
- **Data Validation & Schemas:** Pydantic (included with FastAPI)
- **Database & Migrations:** SQLAlchemy 2.0, Alembic, `psycopg[binary]` (PostgreSQL + SQLite)
- **Data Analysis & Visualization:** Pandas, Matplotlib, Seaborn
- **Timezone Data:** `tzdata` (IANA `Asia/Kolkata` support across platforms)
- **Configuration:** `python-dotenv` (environment variables)
- **Testing:** Pytest & HTTPX (`fastapi.testclient.TestClient`, `httpx.MockTransport`)
- **Version Control:** Git & GitHub

### Planned Future Stack (Upcoming Milestones)

- **Machine Learning:** Scikit-learn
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
│   │   ├── analysis/
│   │   │   ├── __init__.py
│   │   │   └── eda.py                           # M4 Gold Exploratory Data Analysis & visualizations
│   │   ├── config/
│   │   │   ├── __init__.py                      # Environment-based configuration loader
│   │   │   └── zones.py                         # Centralized 10-zone Bengaluru configuration
│   │   ├── api/                                 # API route modules (future milestones)
│   │   ├── features/
│   │   │   ├── __init__.py
│   │   │   └── pipeline.py                      # M4 leakage-free 3h PM2.5 feature builder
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
│   │   │   ├── repositories.py                  # Dialect-aware idempotent upserts & Gold queries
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
│       ├── test_eda.py                          # M4 Gold EDA & visualization tests
│       ├── test_features.py                     # M4 feature alignment, lags, rolling & leakage tests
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
│   └── gold/                # Generated EDA reports & feature datasets under eda/ & features/ (ignored by Git)
├── docs/                    # Project documentation and architecture notes
├── scripts/
│   ├── build_features.py    # M4 CLI runner for leakage-free 3h PM2.5 feature generation
│   ├── run_eda.py           # M4 CLI runner for Gold Exploratory Data Analysis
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
| `INGESTION_INTERVAL_MINUTES` | `15` | Combined-cycle scheduler fallback interval in minutes |
| `OPENAQ_INTERVAL_MINUTES` | `30` | Default scheduler interval when running OpenAQ ingestion alone |
| `OPENMETEO_WEATHER_INTERVAL_MINUTES` | `60` | Default scheduler interval when running Open-Meteo weather alone |
| `OPENMETEO_AIR_QUALITY_INTERVAL_MINUTES` | `60` | Default scheduler interval when running Open-Meteo air quality alone |
| `MEDALLION_INTERVAL_MINUTES` | `60` | Default scheduler interval for `run_medallion.py --schedule` |
| `INGESTION_OVERLAP_MINUTES` | `60` | OpenAQ incremental overlap window in minutes |
| `INGESTION_LOOKBACK_HOURS` | `24` | Initial OpenAQ lookback when no sensor watermark exists |
| `INGESTION_MAX_RETRIES` | `3` | Retry attempts on transient network/5xx/429 errors |
| `INGESTION_RETRY_BACKOFF_SECONDS` | `1.0` | Exponential backoff base delay (`base * 2^attempt`) |
| `INGESTION_MAX_RETRY_DELAY_SECONDS` | `60.0` | Maximum retry backoff cap (including `Retry-After`) |
| `INGESTION_RETRY_JITTER_RATIO` | `0.2` | Symmetric random jitter ratio around backoff delay |
| `OPENAQ_REQUEST_PACE_SECONDS` | `0.25` | Polite delay in seconds between unique OpenAQ sensor fetches |
| `BRONZE_DATA_DIR` | `data/bronze` | Root directory for raw Bronze JSON storage |
| `BRONZE_MAX_SEEN_KEYS` | `250000` | Maximum rolling OpenAQ dedup keys retained in Bronze state |
| `OPENAQ_COVERAGE_RADIUS_KM` | `10.0` | Maximum distance (km) to associate a station with a zone |
| `MONITORING_OUTPUT_DIR` | `data/gold/monitoring` | Output directory for collection health JSON & Markdown reports |
| `PROCESS_LOCK_DIR` | `data/bronze/_state/locks` | Directory for cross-process advisory lock files |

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

## 13. Exploratory Data Analysis & Feature Engineering (Milestone 4)

Milestone 4 builds reusable EDA reports and a leakage-free 3-hour $PM_{2.5}$ forecasting feature dataset directly from Gold tables (`backend/app/analysis/`, `backend/app/features/`).

### 13.1 Exploratory Data Analysis (`backend/app/analysis/eda.py`)

- Queries `gold_hourly_air_quality`, `gold_hourly_weather`, and read-only Silver quality statistics while keeping `ground_observation` and `model_forecast` sources strictly separated.
- Computes counts by zone/parameter/source/unit, $PM_{2.5}$/$PM_{10}$ summary statistics, hourly (`Asia/Kolkata`) and weekday/weekend patterns, zone comparisons, weather-pollution Pearson correlations (reported only when `n >= 3` non-constant aligned pairs exist), missing-value percentages, and timestamp coverage gaps.
- Generates PNG charts using Matplotlib/Seaborn (`pm25_pm10_distributions.png`, `hourly_pm25_pattern.png`, `weekday_vs_weekend_pm25.png`, `zone_pm25_comparison.png`, `weather_pollution_correlations.png`, `missingness_and_coverage.png`), plus `eda_summary.json` and `eda_report.md` under `EDA_OUTPUT_DIR` (`data/gold/eda/`).

### 13.2 Feature Engineering & Target Definition (`backend/app/features/pipeline.py`)

- **Forecast Target:** `target_pm2_5_3h` — the $PM_{2.5}$ concentration exactly `FORECAST_HORIZON_HOURS` (`3`) hours after `timestamp_utc`.
- **Feature Groups:**
  - **Identification & Provenance:** `zone_id`, `zone_name`, `timestamp_utc`, `aq_source`, `aq_source_type`, `aq_unit`, and `weather_source` / `weather_source_type` (when weather data exists).
  - **Time Features (`Asia/Kolkata`):** `hour`, `day`, `month`, `weekday`, `is_weekend`.
  - **Lags (`FEATURE_LAG_HOURS=1,2,3,6,12`):** `pm2_5_current`, `pm2_5_lag_1h`, `pm2_5_lag_2h`, `pm2_5_lag_3h`, `pm2_5_lag_6h`, `pm2_5_lag_12h`.
  - **Rolling Windows (`FEATURE_ROLLING_WINDOWS=3,6,12`):** `pm2_5_rolling_mean_3h`, `pm2_5_rolling_mean_6h`, `pm2_5_rolling_mean_12h` computed over trailing `[t - (w-1)h .. t]` windows (`<= t`).
  - **Weather Features:** Only weather parameters present in `gold_hourly_weather` (e.g., `temperature_2m`, `relative_humidity_2m`, `wind_speed_10m`, `wind_direction_10m`, `surface_pressure`, `precipitation`) aligned strictly at `timestamp_utc == t`.
- **Missing-Data Handling & Leakage Prevention:**
  - Each `(zone_id, aq_source, aq_source_type, aq_unit)` series is processed independently and reindexed onto an exact 1-hour UTC grid before computing `.shift(...)` and `.rolling(...)`, then filtered back to actual observed timestamps `t`.
  - Missing hours and null observations are never forward-filled, backfilled, or interpolated; missing target hours retain `NaN` unless `--drop-missing-target` is specified.
  - Features at `t` strictly use information at or before `t`.

### 13.3 Running EDA and Building Features

```powershell
# Run Exploratory Data Analysis on Gold tables
python scripts/run_eda.py

# Build the 3-hour PM2.5 forecasting feature CSV + metadata
python scripts/build_features.py

# Optional: filter by source/zone, drop missing targets, or select weather source/priority
python scripts/build_features.py --source openmeteo_air_quality --zone central_bengaluru --drop-missing-target
python scripts/build_features.py --weather-source openmeteo_weather --weather-source-priority openmeteo_weather
```

Default outputs are written under `data/gold/eda/` and `data/gold/features/` (both ignored by `.gitignore`).

### 13.4 Weather Source Selection & Known M4 Limitations

- **Weather Source Selection & Ambiguity Handling:** Configure `WEATHER_SOURCE` (explicit single weather source) and/or `WEATHER_SOURCE_PRIORITY` (default `openmeteo_weather`) in `.env` or via `--weather-source` / `--weather-source-priority`. If multiple weather sources exist for the same `(zone_id, timestamp_utc)` and cannot be uniquely resolved by the configured source or priority order (or if incompatible weather units exist for the same parameter), feature generation raises `AmbiguousWeatherSourceError` (CLI exits `1` with an explicit error) rather than silently picking an arbitrary source. Selected `weather_source` and `weather_source_type` provenance are preserved in the output dataset and metadata.
- No ML models are trained or evaluated in M4 (deferred to M5+).
- Sparse or newly initialized Gold tables with fewer than 4 consecutive hours will yield `NaN` values for longer lags and `target_pm2_5_3h`.

---

## 14. Pre-Collection Reliability & Collection Health Monitoring

Before running multi-week (14–30 day) historical collection, AirPulse includes shared-sensor caching, safe watermark synchronization, connection pooling, payload deduplication, cross-process locks, and read-only collection health monitoring.

### 14.1 OpenAQ Shared-Sensor Caching & Watermark Correctness

- **Cycle-Level Caching:** Many Bengaluru OpenAQ stations fall within `10 km` of multiple target zones (e.g., 10 stations / 92 sensors previously produced 402 zone-sensor queries per cycle). `IngestionOrchestrator` resolves station sensor lists once per station and fetches each unique `sensor_id` **once per cycle**, projecting eligible measurements across all matching zones while preserving zone provenance in Bronze envelopes.
- **Deferred Shared Watermarks (`zone_sensor_watermarks` + `sensor_watermarks`):** Query windows `[watermark - overlap, now]` are computed across all matching zones **before** any Bronze writes execute. Zone projection deduplication keys are persisted incrementally, while watermarks advance **only after all intended zone projections for that sensor succeed**, preventing one zone's write from starving subsequent zones or skipping delayed measurements after partial failures. Existing legacy `sensor_watermarks` remain backward-compatible.

### 14.2 HTTP Pooling, Rate-Limit Handling & Duplicate Reduction

- **Connection Pooling:** Provider clients expose `.session()` context managers backed by `create_http_client(..., verify=True)`, reusing a pooled `httpx.Client` per cycle/provider with strict TLS verification always enabled.
- **HTTP 429 & Backoff:** `execute_with_retry()` honors HTTP `Retry-After` headers (seconds or HTTP-date), applies bounded exponential backoff with configurable jitter (`INGESTION_RETRY_JITTER_RATIO`, capped by `INGESTION_MAX_RETRY_DELAY_SECONDS`), sleeps `OPENAQ_REQUEST_PACE_SECONDS` between unique sensor calls, and never retries permanent client errors (`400`, `401`, `403`, `404`). Cycle HTTP `429`/error/retry metrics are logged under `data/bronze/_state/run_logs/`.
- **Open-Meteo Payload Hash Deduplication:** `compute_forecast_payload_hash()` hashes canonical hourly coordinates, timezone, units, timestamps, and values (ignoring volatile `generationtime_ms`). Identical Open-Meteo responses skip duplicate Bronze writes across restarts (`forecast_payload_hashes` in `_state/ingestion_state.json`), while any revised forecast writes a new Bronze file and updates Silver cleanly.

### 14.3 Independent Scheduling, Cross-Process Locks & Crash Recovery

Recommended starting operational intervals:

| Job | Recommended Interval | Command |
|---|---|---|
| OpenAQ ground ingestion | 30 minutes | `python scripts/run_ingestion.py --source openaq --schedule` |
| Open-Meteo weather | 60 minutes | `python scripts/run_ingestion.py --source openmeteo_weather --schedule` |
| Open-Meteo air quality | 60 minutes | `python scripts/run_ingestion.py --source openmeteo_air_quality --schedule` |
| Medallion processing | 60 minutes | `python scripts/run_medallion.py --schedule` |
| Feature generation | Daily | `python scripts/build_features.py --drop-missing-target` |
| Collection health report | Daily | `python scripts/report_collection_health.py` |

- **Cross-Process & SQLite Reliability:** Per-provider (`ingestion_<source>.lock`), state (`ingestion_state.lock`), and Medallion (`medallion.lock`) locks use persistent OS kernel advisory lock files (`msvcrt.locking` on Windows, `fcntl.flock` on POSIX) that are never unlinked on release. In `scripts/run_ingestion.py --schedule`, provider locks stay held across the entire scheduled CLI lifetime (all cycles) and release cleanly on normal shutdown or unhandled exceptions; direct programmatic calls to `IngestionOrchestrator.run_cycle()` do not acquire CLI provider locks, preventing nested lock deadlocks. If a process terminates abruptly, the OS releases its advisory lock so subsequent runs recover cleanly without treating stale metadata as active lock proof. File-backed SQLite connections configure `PRAGMA busy_timeout=10000` and `WAL` mode while preserving PostgreSQL compatibility.
- **Graceful Shutdown:** Scheduler loops intercept `SIGINT`/`SIGTERM` and stop cleanly between sensors/zones (`stop_event`) without corrupting watermarks.

### 14.4 Collection Health Monitoring Report (`scripts/report_collection_health.py`)

Generates a read-only snapshot under `MONITORING_OUTPUT_DIR` (`data/gold/monitoring/collection_health_<timestamp>.{json,md}`):

```powershell
python scripts/report_collection_health.py
```

Reports Bronze/Silver/Gold volume, UTC observation & ingestion freshness, hourly gaps and longest missing streaks, reliability metrics from persisted run logs (`None` when historical logs are unavailable), 3-hour forecasting target yield, and **strictly separates `ground_observation` (`openaq`) from `model_forecast` (`openmeteo_*`) coverage** — distinguishing zones with at least one ground-observation $PM_{2.5}$ hour from zones that actually produce non-null `target_pm2_5_3h` rows, while flagging uncovered zones (e.g., zones lacking a nearby active $PM_{2.5}$ station such as Whitefield).

---

## 15. PM2.5 Forecasting MVP (Milestone 5)

Milestone 5 implements the modular 3-hour $PM_{2.5}$ forecasting pipeline, chronological embargoed evaluation, versioned model artifacts, and reusable prediction interface (`backend/app/models/`, `scripts/train_models.py`, `scripts/predict_pm25.py`). See [docs/M5_FORECASTING.md](docs/M5_FORECASTING.md) for architecture details, source-separation invariants, evaluation thresholds, and current dataset limitations.

```powershell
# Audit readiness and train models when sufficient history exists
python scripts/train_models.py --source-type all

# Read Gold tables read-only without modifying feature files
python scripts/train_models.py --source-type ground_observation --from-db --no-save

# Generate a +3h PM2.5 forecast for a zone using a saved model artifact
python scripts/predict_pm25.py --zone central_bengaluru --source-type ground_observation --model random_forest
```

---

## 16. MLflow Experiment Tracking (Milestone 6)

Milestone 6 adds local SQLite-backed MLflow experiment tracking (`backend/app/models/tracking.py`, `scripts/track_experiments.py`) integrated with `ForecastTrainingPipeline` and `ModelArtifactStore`. See [docs/M6_MLFLOW.md](docs/M6_MLFLOW.md) for tracking URI configuration, schema, and insufficient-data behavior.

```powershell
python scripts/track_experiments.py run --source-type all --from-db --no-save
python scripts/track_experiments.py experiments
python scripts/track_experiments.py runs --limit 20
```

---

## 17. Model Monitoring (Milestone 7)

Milestone 7 adds reusable, source-isolated model monitoring (`backend/app/monitoring/`, `scripts/run_monitoring.py`) covering input data quality, PSI covariate drift, prediction output validity/distribution, saved artifact health, and data sufficiency. See [docs/M7_MODEL_MONITORING.md](docs/M7_MODEL_MONITORING.md) for methodology, thresholds, and integration contracts for FastAPI/Streamlit.

```powershell
python scripts/run_monitoring.py --from-db
python scripts/run_monitoring.py --history --limit 10
```

---

## 18. FastAPI Backend Integration (Milestone 8)

Milestone 8 exposes AirPulse forecasting, model readiness, M7 monitoring reports, zones, and Gold data coverage over modular versioned REST endpoints (`backend/app/api/`, `backend/app/main.py` — see [docs/M8_FASTAPI.md](docs/M8_FASTAPI.md)).

- **Endpoints:** `/health`, `/api/v1/health`, `/api/v1/forecast/{zone}`, `/api/v1/forecast`, `/api/v1/models`, `/api/v1/models/{source_type}`, `/api/v1/models/{source_type}/{model_name}`, `/api/v1/monitoring/latest`, `/api/v1/monitoring/latest/{source_type}`, `/api/v1/monitoring/history`, `/api/v1/zones`, `/api/v1/data/coverage`.
- **Interactive Docs:** `/docs` (Swagger UI), `/redoc` (ReDoc), `/openapi.json`.

```powershell
.\venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

---

## 19. Streamlit Analytics Dashboard (Milestone 9)

Milestone 9 delivers a dark obsidian Streamlit dashboard (`frontend/app.py`) matching [docs/ui-reference.png](docs/ui-reference.png) and backed strictly by FastAPI v1 REST endpoints. See [docs/M9_STREAMLIT_DASHBOARD.md](docs/M9_STREAMLIT_DASHBOARD.md) for architecture, pages, and data integrity guarantees.

- **Pages:** Overview, Zone Explorer, Forecasting (`+3h`), Model Monitoring (5 M7 pillars), Data Coverage, About AirPulse.
- **Launch Commands (run backend & frontend in separate PowerShell terminals):**

```powershell
# Terminal 1: FastAPI backend
.\venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# Terminal 2: Streamlit dashboard (configure AIRPULSE_API_URL in .env if non-default)
.\venv\Scripts\python.exe -m streamlit run frontend/app.py
```

---

## 20. Docker Containerization & Deployment (Milestone 10)

Milestone 10 containerizes the FastAPI backend (`docker/backend.Dockerfile`) and Streamlit dashboard (`docker/frontend.Dockerfile`) with multi-service orchestration (`docker-compose.yml`), non-root container execution, health checks, and persistent bind mounts for `airpulse.db`, `data/`, `models/`, and `mlflow/`. See [docs/M10_DOCKER_DEPLOYMENT.md](docs/M10_DOCKER_DEPLOYMENT.md) for architecture, persistence caveats, cloud hosting guidance, and troubleshooting.

```powershell
# Build and start backend + frontend containers
docker compose build
docker compose up -d

# Inspect container status and logs
docker compose ps
docker compose logs -f

# Stop cleanly (preserve persistent data)
docker compose down
```

*Note: Active Windows ingestion and Medallion schedulers remain external to Compose and are not started automatically inside Docker.*

---

## 21. Planned Development Milestones

| Milestone | Scope | Status |
| :--- | :--- | :--- |
| **M0** | Project foundation, folder structure, FastAPI `/health`, config, tests, and Git setup | Completed |
| **M1** | OpenAQ v3 & Open-Meteo API clients, Bengaluru zones, schemas, coverage audit, and mocked tests | Completed |
| **M2** | Automated Bronze ingestion, incremental OpenAQ overlap/dedup, retries, and 15-minute scheduler | Completed |
| **M3** | Medallion Bronze → Silver → Gold pipeline, SQLAlchemy models, and Alembic migrations | Completed |
| **M4** | Gold Exploratory Data Analysis and leakage-free 3h $PM_{2.5}$ feature engineering | Completed |
| **M5** | Baseline & $PM_{2.5}$ forecasting MVP, chronological embargo evaluation, artifacts & predictor ([M5 Docs](docs/M5_FORECASTING.md)) | Completed (data collection ongoing) |
| **M6** | Local MLflow experiment tracking for source-separated models ([M6 Docs](docs/M6_MLFLOW.md)) | Completed |
| **M7** | Model monitoring: data quality, PSI drift, prediction health & artifact checks ([M7 Docs](docs/M7_MODEL_MONITORING.md)) | Completed |
| **M8** | FastAPI serving, model inventory, monitoring & coverage REST API ([M8 Docs](docs/M8_FASTAPI.md)) | Completed |
| **M9** | Dark-theme Streamlit dashboard integrated with FastAPI ([M9 Docs](docs/M9_STREAMLIT_DASHBOARD.md)) | Completed |
| **M10** | Docker containerization, Compose orchestration & deployment readiness ([M10 Docs](docs/M10_DOCKER_DEPLOYMENT.md)) | Completed |

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
