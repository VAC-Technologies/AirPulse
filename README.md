# AirPulse

**Hyperlocal Air Quality and Urban Microclimate Forecasting Platform Using Automated Data Engineering and MLOps**

> *Predicting tomorrow's pollution risks, one neighbourhood at a time.*

---

## 1. Project Overview

**AirPulse** is a Data Engineering and MLOps platform designed to collect air quality and meteorological data for selected areas of Bengaluru, process it through a structured multi-layer data pipeline, and forecast particulate matter ($PM_{2.5}$) pollution levels using machine learning.

> **Current Project Status (Milestone 0 — Foundation):**
> This repository currently contains only the foundational backend skeleton, environment configuration, directory layout, and health-check API/tests. Automated data collection, database persistence, ETL pipelines, ML training, drift monitoring, and the dashboard are planned for subsequent milestones and are **not yet implemented**.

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

### Current Foundation (Milestone 0)

- **Language:** Python 3.10+
- **Backend Framework:** FastAPI
- **ASGI Server:** Uvicorn (`uvicorn[standard]`)
- **Configuration:** `python-dotenv` (environment variables)
- **Testing:** Pytest & HTTPX (`fastapi.testclient.TestClient`)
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
│   │   ├── main.py          # FastAPI application entrypoint and /health endpoint
│   │   ├── config.py        # Environment-based configuration loader
│   │   ├── api/             # API route modules (future milestones)
│   │   ├── ingestion/       # External API ingestion modules (future milestones)
│   │   ├── database/        # Database models and session setup (future milestones)
│   │   ├── pipelines/       # Bronze/Silver/Gold ETL pipelines (future milestones)
│   │   ├── models/          # ML model training & inference (future milestones)
│   │   └── monitoring/      # Data drift & model monitoring (future milestones)
│   │
│   └── tests/
│       ├── __init__.py
│       └── test_health.py   # Initial backend import and /health tests
│
├── frontend/                # Streamlit UI (future milestones)
├── data/
│   ├── bronze/              # Raw ingested data (ignored by Git)
│   ├── silver/              # Cleaned and validated data (ignored by Git)
│   └── gold/                # Feature-engineered datasets (ignored by Git)
├── docs/                    # Project documentation and architecture notes
├── scripts/                 # Utility and automation scripts
├── models/                  # Saved model artifacts (ignored by Git)
├── docker/                  # Dockerfiles and compose configs (future milestones)
│
├── .env.example             # Sample environment variable configuration
├── .gitignore               # Git exclusion rules
├── LICENSE                  # MIT License
├── README.md                # Project documentation
└── requirements.txt         # Minimal Milestone 0 Python dependencies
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

Default values defined in `backend/app/config.py` (`APP_NAME=AirPulse`, `APP_ENV=development`, `DATABASE_URL=sqlite:///./airpulse.db`) allow the backend to start locally without a `.env` file.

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

## 10. Planned Development Milestones

| Milestone | Scope | Status |
| :--- | :--- | :--- |
| **M0** | Project foundation, folder structure, FastAPI `/health`, config, tests, and Git setup | Completed |
| **M1** | External API integration (air quality & weather ingestion) and Bronze storage | Planned |
| **M2** | Data cleaning, validation, Silver/Gold pipelines, and PostgreSQL integration | Planned |
| **M3** | Baseline & tuned $PM_{2.5}$ forecasting models with MLflow tracking | Planned |
| **M4** | Drift detection, performance monitoring, and controlled retraining | Planned |
| **M5** | Prediction API endpoints and interactive Streamlit dashboard | Planned |
| **M6** | Containerization with Docker and cloud deployment | Planned |

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
