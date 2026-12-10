# AirPulse Milestone 9 — Streamlit Dashboard

## 1. Architecture Overview

Milestone 9 provides a modular, obsidian dark-theme Streamlit frontend (`frontend/`) visually aligned with `docs/ui-reference.png` and backed exclusively by AirPulse's FastAPI v1 endpoints (`backend/app/api/`). The dashboard never imports schedulers, never executes ingestion or model training automatically, and never reads SQLite files directly.

```text
frontend/
  app.py                     # Main Streamlit shell, CSS injection, FastAPI health & navigation
  config.py                  # AIRPULSE_API_URL / AIRPULSE_API_TIMEOUT_SECONDS config
  styles/
    theme.py                 # Dark charcoal/black palette, semantic status colors, Plotly theme
    custom.css               # Custom dark layout, sidebar styling, cards, sub-tiles & watchlist bars
  services/
    api_client.py            # AirPulseAPIClient (httpx) with timeout, HTTP & offline error handling
    dashboard_service.py     # KPI extraction, map frame shaping, trend & matrix transformations
  utils/
    formatters.py            # Explicit missing-value & IST/UTC timestamp formatting
    data_validation.py       # Strict ground_observation vs model_forecast isolation checks
  components/
    sidebar.py               # Vertical nav sidebar + Source Classification & Timezone controls
    header.py                # Page title, backend connection indicator & retrieval timestamp
    metric_cards.py          # Hero PM2.5 card, 4-tile environmental panel, diagnostics rows
    charts.py                # Dark Plotly zone map, spline trend, matrix heatmap, PSI & coverage bars
    tables.py                # Bengaluru Zone Watchlist bar table
    status.py                # Semantic badges & honest unavailable-state panels
  pages/
    overview.py              # Main Bengaluru summary grid matching UI reference composition
    zone_explorer.py         # Per-zone air-quality (ground vs model separated) & weather series
    forecasting.py           # +3h PM2.5 request UI with honest insufficient-data handling
    model_monitoring.py      # 5-pillar M7 monitoring display & saved report history
    data_coverage.py         # Zone coordinates, source comparison & observation freshness
    about.py                 # Project scope, architecture, stack & known limitations
```

---

## 2. Backend & FastAPI Integration

Configured via `.env` / environment variables:
- `AIRPULSE_API_URL` (default: `http://127.0.0.1:8000`)
- `AIRPULSE_API_TIMEOUT_SECONDS` (default: `10.0`)

Endpoints consumed:
- `GET /api/v1/health` — Backend component & database health
- `GET /api/v1/zones` — 10 Bengaluru target zones (`Hebbal`, `Yelahanka`, `Peenya`, `Rajajinagar`, `Vijayanagar`, `Central Bengaluru`, `Whitefield`, `Marathahalli`, `Silk Board`, `Electronic City`)
- `GET /api/v1/data/coverage` — Source-separated Gold PM2.5 and weather coverage
- `GET /api/v1/data/observations` — Source-separated Gold hourly air-quality (`pm2_5`, `pm10`) & weather time series
- `GET /api/v1/models/{source_type}` — Saved M5 artifact availability and production eligibility
- `GET /api/v1/forecast/{zone}` & `POST /api/v1/forecast` — 3-hour PM2.5 prediction inference
- `GET /api/v1/monitoring/latest/{source_type}` & `GET /api/v1/monitoring/history` — Saved M7 reports

---

## 3. Data Integrity Rules Enforced in the UI

- **Strict Source Separation:** `ground_observation` (`OpenAQ`) and `model_forecast` (`Open-Meteo AQ`) are selected independently and validated (`SourceMixingError` if mixed). Weather variables remain explicitly labeled as `Open-Meteo Weather`.
- **No Fake AQI:** Values are labeled strictly as `PM2.5` concentration in `µg/m³`, not CPCB AQI.
- **Honest Unavailable & Missing States:** Null or missing readings render as `Not available` / `Not yet collected` (never `0`), heatmap cells remain blank where hours are missing, and forecasting cleanly reports `Model Unavailable / Insufficient Training Data` while history `< 72h` or no saved artifact exists.
- **Timestamp Clarity:** Backend retrieval time (`Retrieved:`) is displayed separately from source observation timestamps (`Latest Obs`).

---

## 4. Running & Testing

### Install Dependencies
```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Start FastAPI Backend & Streamlit Frontend (Two Terminals)
```powershell
# Terminal 1: FastAPI backend
.\venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# Terminal 2: Streamlit dashboard
.\venv\Scripts\python.exe -m streamlit run frontend/app.py
```

### Run Tests
```powershell
# Full backend regression suite (M0-M8 + additive observations endpoint)
.\venv\Scripts\python.exe -m pytest backend/tests -q

# Automated frontend unit + Streamlit AppTest suite
.\venv\Scripts\python.exe -m pytest frontend/tests -v
```

---

## 5. Known Limitations

- Real OpenAQ ground observations currently lack active coverage in `Whitefield`, which explicitly reports `0` hours.
- Until multi-week automated collection reaches `>= 72h` (14–30 days recommended) and validated M5 artifacts are trained, the Forecasting page transparently surfaces `Model unavailable / Insufficient training data` rather than generating placeholder values.
