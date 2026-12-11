"""Static validation, security, and runtime-config checks for AirPulse M10 Dockerization."""

from pathlib import Path
import re
import yaml

from frontend.config import get_frontend_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def test_docker_artifacts_and_docs_exist() -> None:
    """Verify all required M10 Docker, Compose, ignore, and documentation files exist."""
    expected = [
        PROJECT_ROOT / ".dockerignore",
        PROJECT_ROOT / "docker-compose.yml",
        PROJECT_ROOT / "docker" / "backend.Dockerfile",
        PROJECT_ROOT / "docker" / "frontend.Dockerfile",
        PROJECT_ROOT / "docker" / "requirements.frontend.txt",
        PROJECT_ROOT / "docs" / "M10_DOCKER_DEPLOYMENT.md",
    ]
    for path in expected:
        assert path.is_file(), f"Missing M10 artifact: {path}"


def test_dockerignore_excludes_secrets_venvs_databases_and_generated_data() -> None:
    """Ensure .dockerignore prevents secrets, virtualenvs, DBs, and data from entering build context."""
    lines = {
        line.strip()
        for line in (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for pattern in (
        ".env",
        ".env.*",
        "venv/",
        "*.db",
        "*.db-wal",
        "*.db-shm",
        "data/",
        "models/",
        "mlflow/",
        "*.log",
        ".git/",
    ):
        assert pattern in lines, f"Missing security/build-context exclusion: {pattern}"


def test_dockerfiles_non_root_healthchecks_and_no_baked_secrets() -> None:
    """Verify both Dockerfiles use Python 3.10, non-root user, stdlib healthchecks, and no secrets."""
    backend_df = (PROJECT_ROOT / "docker" / "backend.Dockerfile").read_text(encoding="utf-8")
    frontend_df = (PROJECT_ROOT / "docker" / "frontend.Dockerfile").read_text(encoding="utf-8")

    for name, content in (("backend.Dockerfile", backend_df), ("frontend.Dockerfile", frontend_df)):
        assert "FROM python:3.10-slim" in content, name
        assert "USER airpulse" in content, name
        assert "OPENAQ_API_KEY" not in content, name
        assert not re.search(r"(^|[\s/])\.env($|[\s.])", content), name
        assert "urllib.request" in content, f"{name} healthcheck must not depend on missing curl/wget"

    assert "EXPOSE 8000" in backend_df
    assert "uvicorn backend.app.main:app --host 0.0.0.0" in backend_df
    assert "/health" in backend_df

    assert "EXPOSE 8501" in frontend_df
    assert "streamlit run frontend/app.py --server.address=0.0.0.0" in frontend_df
    assert "/_stcore/health" in frontend_df
    assert "frontend/" in frontend_df
    assert ".streamlit/" in frontend_df


def test_docker_compose_services_persistence_networking_and_scheduler_isolation() -> None:
    """Validate Compose YAML schema, internal backend URL, persistent mounts, and no active schedulers."""
    compose = yaml.safe_load((PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]

    # Strict M10 rule: API + dashboard only, never duplicate active Windows schedulers
    assert set(services.keys()) == {"backend", "frontend"}

    backend = services["backend"]
    assert backend["restart"] == "unless-stopped"
    assert "${BACKEND_PORT:-8000}:8000" in backend["ports"]
    assert "OPENAQ_API_KEY" not in backend["environment"]
    assert backend["volumes"] == [
        "./airpulse.db:/app/airpulse.db",
        "./data:/app/data",
        "./models:/app/models",
        "./mlflow:/app/mlflow",
    ]
    assert "/health" in " ".join(backend["healthcheck"]["test"])

    frontend = services["frontend"]
    assert frontend["restart"] == "unless-stopped"
    assert "${FRONTEND_PORT:-8501}:8501" in frontend["ports"]
    assert frontend["environment"]["AIRPULSE_API_URL"] == "http://backend:8000"
    assert frontend["depends_on"]["backend"]["condition"] == "service_healthy"
    assert "/_stcore/health" in " ".join(frontend["healthcheck"]["test"])


def test_frontend_config_accepts_docker_service_hostname(monkeypatch) -> None:
    """Ensure frontend configuration resolves container AIRPULSE_API_URL cleanly."""
    monkeypatch.setenv("AIRPULSE_API_URL", "http://backend:8000/")
    cfg = get_frontend_config()
    assert cfg.api_url == "http://backend:8000"
