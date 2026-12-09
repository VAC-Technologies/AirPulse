# AirPulse

**Hyperlocal Air Quality and Urban Microclimate Forecasting Platform Using Automated Data Engineering and MLOps**

> *Predicting tomorrow's pollution risks, one neighbourhood at a time.*

---

## 1. Project Overview

**AirPulse** is a Data Engineering and MLOps platform designed to collect air quality and meteorological data for selected areas of Bengaluru, process it through a structured multi-layer data pipeline, and forecast particulate matter ($PM_{2.5}$) pollution levels using machine learning.

> **Current Project Status (Milestone 1 — Data Source Integration):**
> Milestone 0 (foundation, FastAPI `/health`, configuration, tests) and Milestone 1 (OpenAQ v3 client, Open-Meteo weather & air-quality forecast clients, centralized Bengaluru target zones, normalized ingestion schemas, coverage audit, and mocked tests) are implemented. Automated scheduling, database persistence, ETL pipelines, ML training, drift monitoring, and the Streamlit dashboard remain planned for future milestones and are **not yet running or implemented**.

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

### Current Foundation (Milestones 0 & 1)

- **Language:** Python 3.10+
- **Backend Framework:** FastAPI
- **ASGI Server:** Uvicorn (`uvicorn[standard]`)
- **HTTP Client:** HTTPX
- **Data Validation & Schemas:** Pydantic (included with FastAPI)
- **Timezone Data:** `tzdata` (IANA `Asia/Kolkata` support across platforms)
- **Configuration:** `python-dotenv` (environment variables)
- **Testing:** Pytest & HTTPX (`fastapi.testclient.TestClient`, `httpx.MockTransport`)
- **Version Control:** Git & GitHub

### Planned Future Stack (Upcoming Milestones)

- **Data Processing & ML:** Pandas, Scikit-learn
- **Workflow Orchestration:** Prefect
- **Database:** PostgreSQL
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
│   │   │   ├── http_client.py                   # Shared HTTPX GET, timeout, error, and timestamp helpers
│   │   │   ├── schemas.py                       # Normalized measurement, forecast, & coverage schemas
│   │   │   ├── openaq_client.py                 # OpenAQ API v3 client
│   │   │   ├── openmeteo_common.py              # Shared Open-Meteo hourly normalization helpers
│   │   │   ├── openmeteo_weather_client.py      # Open-Meteo Weather Forecast API client
│   │   │   ├── openmeteo_air_quality_client.py  # Open-Meteo Air Quality Forecast API client
│   │   │   ├── coverage.py                      # Haversine-based OpenAQ station coverage audit
│   │   │   └── data_source_service.py           # Unified M1 data source service facade
│   │   ├── database/                            # Database models and session setup (future milestones)
│   │   ├── pipelines/                           # Bronze/Silver/Gold ETL pipelines (future milestones)
│   │   ├── models/                              # ML model training & inference (future milestones)
│   │   └── monitoring/                          # Data drift & model monitoring (future milestones)
│   │
│   └── tests/
│       ├── __init__.py
│       ├── test_health.py                       # M0 backend import and /health tests
│       ├── test_zones.py                        # Bengaluru zone configuration tests
│       ├── test_openaq_client.py                # Mocked OpenAQ v3 client tests
│       ├── test_openmeteo_weather_client.py     # Mocked Open-Meteo weather client tests
│       ├── test_openmeteo_air_quality_client.py # Mocked Open-Meteo air-quality client tests
│       └── test_coverage.py                     # Haversine & coverage audit tests
│
├── frontend/                # Streamlit UI (future milestones)
├── data/
│   ├── bronze/              # Raw ingested data (ignored by Git)
│   ├── silver/              # Cleaned and validated data (ignored by Git)
│   └── gold/                # Feature-engineered datasets (ignored by Git)
├── docs/                    # Project documentation and architecture notes
├── scripts/
│   └── test_data_sources.py # Manual M1 API connectivity verification script
├── models/                  # Saved model artifacts (ignored by Git)
├── docker/                  # Dockerfiles and compose configs (future milestones)
│
├── .env.example             # Sample environment variable configuration
├── .gitignore               # Git exclusion rules
├── LICENSE                  # MIT License
├── README.md                # Project documentation
└── requirements.txt         # Minimal M0 + M1 Python dependencies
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

### 10.7 Current M1 Limitations

- Data fetching is strictly on-demand via Python clients/scripts; no continuous ingestion pipeline or 15-minute scheduler is active.
- Fetched data is returned in memory as normalized Pydantic objects and is not persisted to a database or Bronze/Silver/Gold storage yet.
- OpenAQ station discovery and measurements require a valid `OPENAQ_API_KEY`.

---

## 11. Planned Development Milestones

| Milestone | Scope | Status |
| :--- | :--- | :--- |
| **M0** | Project foundation, folder structure, FastAPI `/health`, config, tests, and Git setup | Completed |
| **M1** | OpenAQ v3 & Open-Meteo API clients, Bengaluru zones, schemas, coverage audit, and mocked tests | Completed |
| **M2** | Data cleaning, validation, Silver/Gold pipelines, and PostgreSQL integration | Planned |
| **M3** | Baseline & tuned $PM_{2.5}$ forecasting models with MLflow tracking | Planned |
| **M4** | Drift detection, performance monitoring, and controlled retraining | Planned |
| **M5** | Prediction API endpoints and interactive Streamlit dashboard | Planned |
| **M6** | Containerization with Docker and cloud deployment | Planned |

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
