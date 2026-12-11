# AirPulse — M10 Dockerization & Deployment Readiness

Milestone 10 packages the AirPulse FastAPI backend (M8) and dark-theme Streamlit dashboard (M9) into isolated, non-root Python 3.10 containers orchestrated via Docker Compose while preserving all existing local environmental data, model artifacts, MLflow tracking stores, and Windows ingestion schedulers.

---

## 1. Docker Architecture Overview

Docker Compose manages two runtime services connected on a private bridge network (`airpulse-net`):

1. **`backend` (`docker/backend.Dockerfile`)**
   - Base image: `python:3.10-slim` running as non-root user `airpulse` (`UID=1000`, `GID=1000`).
   - Serves `backend.app.main:app` with Uvicorn bound to `0.0.0.0:${PORT:-8000}` (host-mapped via `${BACKEND_PORT:-8000}:8000`).
   - Checks `GET http://127.0.0.1:${PORT:-8000}/health` via Python `urllib.request` (no `curl`/`wget` binary needed).
2. **`frontend` (`docker/frontend.Dockerfile`)**
   - Base image: `python:3.10-slim` running as non-root user `airpulse` (`UID=1000`, `GID=1000`).
   - Serves `frontend/app.py` with Streamlit bound to `0.0.0.0:${PORT:-8501}` (host-mapped via `${FRONTEND_PORT:-8501}:8501`).
   - Communicates with the backend over Docker DNS using `AIRPULSE_API_URL=http://backend:8000` (set explicitly in `docker-compose.yml`, leaving host `.env` `127.0.0.1:8000` intact for native local development).
   - Waits for `backend` (`condition: service_healthy`) and runs its own health check on `/_stcore/health`.

### Ingestion Schedulers Note
The four active Windows schedulers (**OpenAQ** every 30m, **Open-Meteo Weather** every 60m, **Open-Meteo Air Quality** every 60m, and **Medallion** every 60m) remain **outside Docker Compose** for M10. Do not run extra scheduler containers against the same SQLite database simultaneously.

---

## 2. Prerequisites

- Docker Desktop (Windows 11 / macOS) or Docker Engine + Compose v2 (`docker compose version`).
- Port `8000` and `8501` free on the host (or override `BACKEND_PORT` / `FRONTEND_PORT` in `.env` — e.g. if native Windows Uvicorn/Streamlit processes already occupy them).
- Existing `./airpulse.db` populated via Alembic/Medallion (or see Section 9 before first startup on a brand-new clone).

---

## 3. Project Docker File Structure

```text
AirPulse/
├── .dockerignore                  # Excludes .env, venv/, *.db*, data/, models/, mlflow/, logs/, .git/
├── .env.example                   # Placeholder configuration + optional BACKEND_PORT / FRONTEND_PORT
├── docker-compose.yml             # Backend + frontend orchestration, bridge network, bind mounts, healthchecks
├── docker/
│   ├── backend.Dockerfile         # Python 3.10-slim FastAPI + Uvicorn image (non-root)
│   ├── frontend.Dockerfile        # Python 3.10-slim Streamlit + branding image (non-root)
│   └── requirements.frontend.txt  # Minimal frontend-only dependencies aligned with requirements.txt
└── docs/
    └── M10_DOCKER_DEPLOYMENT.md   # This deployment guide
```

---

## 4. Environment Variable Setup

1. Ensure `.env` exists only on the host (never copied into images — `.dockerignore` blocks `.env` and `.env.*`).
2. Copy defaults on fresh setups:
   ```powershell
   Copy-Item .env.example .env
   ```
3. Key Compose environment behavior:
   - `BACKEND_PORT` (default `8000`) and `FRONTEND_PORT` (default `8501`) control host port bindings.
   - `frontend` always receives `AIRPULSE_API_URL=http://backend:8000` inside the Compose network.
   - `OPENAQ_API_KEY` is intentionally **not** passed into API serving or dashboard containers; secrets remain external to images and are never placed in Docker `ARG` or `ENV` image layers.

---

## 5. How to Build Images

From the repository root:

```powershell
docker compose build
```

To build a single service:

```powershell
docker compose build backend
docker compose build frontend
```

---

## 6. How to Start the Application

```powershell
docker compose up -d
```

Inspect container status and health (`healthy`):

```powershell
docker compose ps
```

---

## 7. How to Access the Dashboard

Open in your browser:

- Local default: `http://localhost:8501`
- Custom `FRONTEND_PORT`: `http://localhost:<FRONTEND_PORT>`

Both AirPulse and VAC Technologies branding logos, all six dashboard pages, and FastAPI connectivity work inside the container.

---

## 8. How to Access FastAPI and Swagger

- Root liveness check: `http://localhost:8000/health`
- Verified v1 component health: `http://localhost:8000/api/v1/health`
- Interactive Swagger UI: `http://localhost:8000/docs`
- OpenAPI schema: `http://localhost:8000/openapi.json`

---

## 9. Database & Data Persistence Strategy

`docker-compose.yml` bind-mounts existing host artifacts into `/app/` rather than baking data into immutable layers or keeping SQLite in an ephemeral container filesystem:

| Host Path | Container Path | Contents |
| :--- | :--- | :--- |
| `./airpulse.db` | `/app/airpulse.db` | Primary Silver/Gold/Medallion SQLite database |
| `./data` | `/app/data` | Bronze raw envelopes, Silver/Gold exports, EDA, features, M7 monitoring reports |
| `./models` | `/app/models` | Trained M5 `joblib` artifacts and `latest.json` pointers |
| `./mlflow` | `/app/mlflow` | M6 `mlflow.db` backend store and artifacts |

### Important Fresh-Clone & SQLite WAL Guidance
1. **Fresh clones without `./airpulse.db`:** Do **not** run `docker compose up -d` before `./airpulse.db` exists as a file — Docker will otherwise create an empty directory named `airpulse.db/`. Initialize the database file cleanly first:
   ```powershell
   .\venv\Scripts\python.exe -m alembic upgrade head
   ```
   *(Or on a Linux Docker-only host: `New-Item -ItemType File airpulse.db` / `touch airpulse.db` followed by `docker compose run --rm backend alembic upgrade head`.)*
2. **Active Windows schedulers + SQLite WAL mode:** AirPulse enables SQLite `PRAGMA journal_mode=WAL`, creating `airpulse.db-wal` and `airpulse.db-shm` beside `airpulse.db`. On Windows Docker Desktop (WSL2), concurrent access to a single WAL-mode SQLite file simultaneously from Windows host processes and a Linux container can cause locking or miss uncheckpointed `-wal` frames. Before relying on containerized writes, pause host writers or run `PRAGMA wal_checkpoint(TRUNCATE);` cleanly, or store SQLite inside a mounted directory (e.g. `./db/airpulse.db` mapped `./db:/app/db` with `DATABASE_URL=sqlite:///./db/airpulse.db`) so `-wal`/`-shm` sidecars also live inside the mounted volume.

---

## 10. How to Stop and Restart Containers

```powershell
# Graceful stop (preserves bind-mounted database, data/, models/, mlflow/)
docker compose down

# Restart without rebuilding images
docker compose restart
```

> **Caution:** Never run `docker compose down -v` as a routine command, as `-v` removes declared Docker volumes.

---

## 11. How to Inspect Logs

```powershell
# Stream combined logs
docker compose logs -f

# Backend or frontend only
docker compose logs -f backend
docker compose logs -f frontend
```

---

## 12. How to Rebuild After Code Changes

```powershell
docker compose up -d --build
```

---

## 13. Troubleshooting Common Docker Issues

1. **Port already in use (`8000` or `8501`):** Native Windows Uvicorn or Streamlit may already be listening. Either stop the native server or set `BACKEND_PORT=18000` / `FRONTEND_PORT=18501` in `.env` before `docker compose up -d`.
2. **`frontend` reports `Backend Unavailable`:** Check `docker compose ps` and `docker compose logs backend`. Verify `AIRPULSE_API_URL=http://backend:8000` is active inside the `frontend` container (`docker compose exec frontend env`).
3. **Database tables missing (`/api/v1/health` reports `degraded`):** Ensure `./airpulse.db` is a valid Alembic-migrated file and not an empty directory created by Docker when mounting a missing host file.
4. **Permission denied on Linux bind mounts:** Containers run as `UID=1000` / `GID=1000`. Match host directory ownership or rebuild with `--build-arg APP_UID=$(id -u) --build-arg APP_GID=$(id -g)`.

---

## 14. Cloud Deployment Recommendations

- **Suitable Low-Cost Hosting Options:**
  - **Single Linux VM (e.g. AWS Lightsail / DigitalOcean Droplet / Oracle / Azure B-series / Hetzner):** Simplest fit for AirPulse's stateful file architecture — clone repo, attach persistent root/block storage, run `alembic upgrade head`, run ingestion/Medallion cron or systemd units alongside `docker compose up -d` behind a reverse proxy (Caddy/Nginx + HTTPS).
  - **Persistent-Disk PaaS (Render with Persistent Disk, Railway with Volume, Fly.io with Volume):** Works if persistent storage is attached explicitly at `/app/data`, `/app/models`, `/app/mlflow`, and the SQLite directory (`./db`). Configure dynamic `$PORT` (supported out of the box by both Dockerfiles).
- **Important Warnings:**
  - **Do not rely on ephemeral free-tier filesystems.** Free dynos/sleepable containers wipe local `airpulse.db`, `data/`, `models/`, and `mlflow/` on every deploy or container recycle.
  - **SQLite concurrency limits:** SQLite supports only a single writer at a time (`database is locked` under multi-instance horizontal scaling). If deploying multiple API replicas or separate cloud ingestion workers, migrate `DATABASE_URL` to managed PostgreSQL (already supported cleanly by SQLAlchemy + `psycopg` in `requirements.txt` and `backend/app/database/connection.py`).

---

## 15. Known Limitations & Future Improvements

- Docker Compose starts only API (`backend`) and UI (`frontend`); scheduled Bronze ingestion and Medallion ETL remain host-managed for M10.
- An optional future Compose scheduler service would only be safe once ingestion, Medallion, and API share a managed PostgreSQL database or coordinate single-host Linux file locks cleanly (do not enable duplicate schedulers concurrently with active Windows processes).
- **Example optional future pattern (disabled / documentation only):**
  ```yaml
  # Future optional profile once Windows host schedulers are retired or using PostgreSQL:
  # ingestion:
  #   build: { context: ., dockerfile: docker/backend.Dockerfile }
  #   command: ["python", "scripts/run_ingestion.py", "--schedule"]
  #   env_file: [.env]
  #   profiles: ["scheduler"]
  ```
