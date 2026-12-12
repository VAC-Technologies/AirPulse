"""Comprehensive API integration tests for AirPulse Milestone 8 FastAPI routes."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np

from backend.app.config import Settings
from backend.app.database import (
    GoldHourlyAirQuality,
    GoldHourlyWeather,
    create_db_engine,
    create_session_factory,
    init_db,
    session_scope,
)
from backend.app.main import create_app
from backend.app.models.artifacts import ModelArtifactStore
from backend.app.models.trainer import ForecastTrainingPipeline, TrainingConfig
from backend.app.monitoring.service import ModelMonitoringService, MonitoringConfig
from backend.tests.test_forecasting import _build_synthetic_feature_frame


def _build_isolated_test_env(tmp_path: Path) -> tuple[TestClient, Path, Path, Path]:
    """Create an isolated FastAPI TestClient backed by synthetic DB, models, and reports."""
    db_path = tmp_path / "api_test.db"
    models_dir = tmp_path / "models"
    mon_dir = tmp_path / "monitoring"
    coll_dir = tmp_path / "collection_health"

    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    init_db(engine)
    session_factory = create_session_factory(engine)
    t0 = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)

    with session_scope(session_factory) as session:
        for zone_id in ("central_bengaluru", "hebbal"):
            for h in range(20):
                ts = t0 + timedelta(hours=h)
                val = 45.0 + 5.0 * np.sin(2.0 * np.pi * h / 24.0)
                session.add(
                    GoldHourlyAirQuality(
                        zone_id=zone_id,
                        zone_name=zone_id.replace("_", " ").title(),
                        hour_utc=ts,
                        parameter="pm2_5",
                        unit="ug/m3",
                        source="openaq",
                        source_type="ground_observation",
                        avg_value=float(round(val, 4)),
                        min_value=float(round(val, 4)),
                        max_value=float(round(val, 4)),
                        measurement_count=1,
                        missing_count=0,
                        data_quality_flag="valid",
                    )
                )
                session.add(
                    GoldHourlyWeather(
                        zone_id=zone_id,
                        zone_name=zone_id.replace("_", " ").title(),
                        hour_utc=ts,
                        parameter="temperature_2m",
                        unit="degC",
                        source="openmeteo_weather",
                        source_type="model_forecast",
                        avg_value=24.5,
                        min_value=24.5,
                        max_value=24.5,
                        measurement_count=1,
                        missing_count=0,
                        data_quality_flag="valid",
                    )
                )

    # Train 1 validated model_forecast artifact and 1 unvalidated ground_observation artifact
    store = ModelArtifactStore(models_dir)
    pipeline = ForecastTrainingPipeline(artifact_store=store)

    from backend.app.config.zones import BENGALURU_ZONES

    valid_forecast_df = _build_synthetic_feature_frame(
        hours=96,
        zones=tuple(z.zone_id for z in BENGALURU_ZONES),
        source="openmeteo_air_quality",
        source_type="model_forecast",
    )
    pipeline.train_for_source_type(
        valid_forecast_df,
        source_type="model_forecast",
        model_names=("persistence", "random_forest"),
        config=TrainingConfig(min_sufficient_hours=48, min_partition_rows=10, min_r2_samples=15),
    )

    short_ground_df = _build_synthetic_feature_frame(
        hours=30,
        zones=("central_bengaluru", "hebbal"),
        source="openaq",
        source_type="ground_observation",
    )
    pipeline.train_for_source_type(
        short_ground_df,
        source_type="ground_observation",
        model_names=("persistence",),
        config=TrainingConfig(
            min_sufficient_hours=72,
            min_partition_rows=5,
            min_r2_samples=30,
            allow_insufficient_data=True,
        ),
    )

    # Persist 1 saved M7 monitoring report (only for ground_observation; leave model_forecast missing to test partial 404/latest)
    mon_service = ModelMonitoringService(models_dir=models_dir, output_dir=mon_dir)
    mon_service.monitor_source_type(
        short_ground_df,
        source_type="ground_observation",
        config=MonitoringConfig(min_sufficient_hours=72, staleness_hours=10_000.0),
        save_outputs=True,
    )

    test_settings = Settings(
        app_name="AirPulse",
        app_env="testing",
        database_url=f"sqlite:///{db_path.as_posix()}",
        model_artifacts_dir=str(models_dir),
        model_monitoring_dir=str(mon_dir),
        monitoring_output_dir=str(coll_dir),
        api_cors_origins=("http://localhost:8501",),
    )
    app = create_app(app_settings=test_settings, db_engine=engine)
    client = TestClient(app)
    return client, models_dir, mon_dir, db_path


def test_health_and_v1_component_health(tmp_path: Path) -> None:
    """Verify legacy /health, verified /api/v1/health, and degraded uninitialized DB state."""
    client, _, _, _ = _build_isolated_test_env(tmp_path)

    r_legacy = client.get("/health")
    assert r_legacy.status_code == 200
    assert r_legacy.json() == {"status": "healthy", "application": "AirPulse", "version": "0.1.0"}

    r_v1 = client.get("/api/v1/health")
    assert r_v1.status_code == 200
    body = r_v1.json()
    assert body["status"] == "healthy"
    assert body["components"]["database"]["status"] == "healthy"
    assert body["components"]["model_artifacts"]["status"] == "healthy"
    assert body["components"]["monitoring_reports"]["status"] == "healthy"

    # Uninitialized DB reports degraded cleanly rather than falsely claiming healthy
    empty_engine = create_db_engine(f"sqlite:///{(tmp_path / 'empty.db').as_posix()}")
    degraded_settings = Settings(
        app_name="AirPulse",
        app_env="testing",
        database_url=f"sqlite:///{(tmp_path / 'empty.db').as_posix()}",
        model_artifacts_dir=str(tmp_path / "no_models"),
        model_monitoring_dir=str(tmp_path / "no_mon"),
    )
    degraded_client = TestClient(create_app(app_settings=degraded_settings, db_engine=empty_engine))
    r_deg = degraded_client.get("/api/v1/health")
    assert r_deg.status_code == 200
    deg_body = r_deg.json()
    assert deg_body["status"] == "degraded"
    assert deg_body["components"]["database"]["status"] == "degraded"
    assert "gold_hourly_air_quality" in deg_body["components"]["database"]["details"]["missing_tables"]

    # Uninitialized DB data/coverage must return 503 cleanly
    r_cov_err = degraded_client.get("/api/v1/data/coverage")
    assert r_cov_err.status_code == 503
    assert r_cov_err.json()["error"]["code"] == "database_uninitialized"


def test_zones_and_data_coverage_endpoints(tmp_path: Path) -> None:
    """Verify /api/v1/zones and source-separated /api/v1/data/coverage."""
    client, _, _, _ = _build_isolated_test_env(tmp_path)

    r_zones = client.get("/api/v1/zones")
    assert r_zones.status_code == 200
    z_data = r_zones.json()
    assert z_data["count"] == 10
    assert "not confirmed" in z_data["coordinate_note"]
    assert any(z["zone_id"] == "whitefield" for z in z_data["zones"])

    r_cov = client.get("/api/v1/data/coverage")
    assert r_cov.status_code == 200
    cov = r_cov.json()
    assert cov["total_configured_zones"] == 10
    assert cov["sources"]["ground_observation"]["covered_zones_count"] == 2
    assert "whitefield" in cov["sources"]["ground_observation"]["uncovered_zones"]
    assert cov["sources"]["ground_observation"]["total_pm25_rows"] == 40
    assert cov["sources"]["model_forecast"]["total_pm25_rows"] == 0
    assert len(cov["weather_coverage"]["sources"]) == 1

    r_obs = client.get("/api/v1/data/observations", params={"zone_id": "central_bengaluru"})
    assert r_obs.status_code == 200
    obs_data = r_obs.json()
    assert obs_data["zone_filter"] == "central_bengaluru"
    assert obs_data["sources"]["ground_observation"]["latest_by_zone"]["central_bengaluru"]["pm2_5"]["avg_value"] is not None
    assert obs_data["sources"]["model_forecast"]["latest_by_zone"]["central_bengaluru"]["pm2_5"] is None
    assert len(obs_data["weather_latest_by_zone"]["central_bengaluru"]) == 1

    assert client.get("/api/v1/data/observations", params={"zone_id": "invalid_zone"}).status_code == 400
    assert client.get("/api/v1/data/observations", params={"source_type": "invalid_src"}).status_code == 400
    assert client.get("/api/v1/data/observations", params={"limit_hours": 0}).status_code == 400


def test_models_catalog_detail_and_eligibility(tmp_path: Path) -> None:
    """Verify /api/v1/models distinguishes existence, loadability, and production eligibility."""
    client, _, _, _ = _build_isolated_test_env(tmp_path)

    r_all = client.get("/api/v1/models")
    assert r_all.status_code == 200
    sources = r_all.json()["sources"]
    assert set(sources.keys()) == {"ground_observation", "model_forecast"}

    # Unvalidated ground persistence artifact: exists & loads, NOT production eligible
    g_pers = sources["ground_observation"]["models"]["persistence"]
    assert g_pers["artifact_exists"] is True
    assert g_pers["load_succeeded"] is True
    assert g_pers["has_sufficient_evaluation_evidence"] is False
    assert g_pers["production_eligible"] is False

    # Validated model_forecast RF artifact: production eligible
    m_rf = sources["model_forecast"]["models"]["random_forest"]
    assert m_rf["artifact_exists"] is True
    assert m_rf["load_succeeded"] is True
    assert m_rf["has_sufficient_evaluation_evidence"] is True
    assert m_rf["production_eligible"] is True

    r_single = client.get("/api/v1/models/ground_observation/persistence")
    assert r_single.status_code == 200
    assert r_single.json()["model_name"] == "persistence"

    # Missing model artifact -> 404
    r_missing = client.get("/api/v1/models/ground_observation/random_forest")
    assert r_missing.status_code == 404
    assert r_missing.json()["error"]["code"] == "model_artifact_not_found"

    # Invalid source_type -> 400
    r_bad_src = client.get("/api/v1/models/fake_source")
    assert r_bad_src.status_code == 400
    assert r_bad_src.json()["error"]["code"] == "invalid_source_type"

    # Invalid model_name -> 400
    r_bad_mod = client.get("/api/v1/models/ground_observation/xgboost")
    assert r_bad_mod.status_code == 400
    assert r_bad_mod.json()["error"]["code"] == "invalid_model_name"


def test_forecast_get_post_validation_source_isolation_and_errors(tmp_path: Path) -> None:
    """Verify GET/POST forecasting routes, error codes, and strict source isolation."""
    client, models_dir, _, _ = _build_isolated_test_env(tmp_path)

    # GET ground_observation persistence forecast with explicit evaluation_only opt-in
    r_get = client.get(
        "/api/v1/forecast/central_bengaluru",
        params={
            "source_type": "ground_observation",
            "model_name": "persistence",
            "evaluation_only": "true",
        },
    )
    assert r_get.status_code == 200
    body = r_get.json()
    assert body["zone_id"] == "central_bengaluru"
    assert body["source_type"] == "ground_observation"
    assert body["model_name"] == "persistence"
    assert body["horizon_hours"] == 3
    assert body["production_eligible"] is False
    assert body["quality_status"] == "insufficient_data"
    assert body["evaluation_only"] is True
    assert body["feature_source"] == "gold_database"

    # POST model_forecast random_forest forecast using supplied payload features
    r_post = client.post(
        "/api/v1/forecast",
        json={
            "zone_id": "central_bengaluru",
            "source_type": "model_forecast",
            "model_name": "random_forest",
            "horizon_hours": 3,
            "features": {
                "timestamp_utc": "2026-12-10T12:00:00Z",
                "pm2_5_current": 31.5,
                "temperature_2m": 25.0,
                "relative_humidity_2m": 55.0,
                "wind_speed_10m": 3.0,
            },
        },
    )
    assert r_post.status_code == 200
    p_body = r_post.json()
    assert p_body["source_type"] == "model_forecast"
    assert p_body["production_eligible"] is True
    assert p_body["feature_source"] == "request_payload"
    assert p_body["warnings"]  # Missing optional lag features reported cleanly

    # Invalid zone -> 400
    r_bad_zone = client.get(
        "/api/v1/forecast/unknown_zone",
        params={"source_type": "ground_observation", "model_name": "persistence"},
    )
    assert r_bad_zone.status_code == 400
    assert r_bad_zone.json()["error"]["code"] == "invalid_zone"

    # Invalid horizon != 3 -> 400
    r_bad_horizon = client.get(
        "/api/v1/forecast/central_bengaluru",
        params={"source_type": "ground_observation", "model_name": "persistence", "horizon_hours": 6},
    )
    assert r_bad_horizon.status_code == 400
    assert r_bad_horizon.json()["error"]["code"] == "unsupported_horizon"

    # Uncovered zone with no Gold DB rows -> 503 insufficient_data
    r_no_data = client.get(
        "/api/v1/forecast/whitefield",
        params={
            "source_type": "ground_observation",
            "model_name": "persistence",
            "evaluation_only": "true",
        },
    )
    assert r_no_data.status_code == 503
    assert r_no_data.json()["error"]["code"] == "insufficient_data"

    # Source isolation: POST payload with conflicting aq_source_type -> 400 invalid_source_type
    r_mix = client.post(
        "/api/v1/forecast",
        json={
            "zone_id": "central_bengaluru",
            "source_type": "model_forecast",
            "model_name": "random_forest",
            "features": {
                "timestamp_utc": "2026-12-10T12:00:00Z",
                "aq_source_type": "ground_observation",
                "pm2_5_current": 31.5,
            },
        },
    )
    assert r_mix.status_code == 400
    assert r_mix.json()["error"]["code"] == "invalid_source_type"

    # Missing required feature pm2_5_current -> 400 invalid_forecast_input
    r_missing_feat = client.post(
        "/api/v1/forecast",
        json={
            "zone_id": "central_bengaluru",
            "source_type": "model_forecast",
            "model_name": "random_forest",
            "features": {"timestamp_utc": "2026-12-10T12:00:00Z"},
        },
    )
    assert r_missing_feat.status_code == 400
    assert r_missing_feat.json()["error"]["code"] == "invalid_forecast_input"

    # Schema validation error on POST -> 422 validation_error
    r_schema = client.post(
        "/api/v1/forecast",
        json={"zone_id": "central_bengaluru", "source_type": "bogus_type"},
    )
    assert r_schema.status_code == 422
    assert r_schema.json()["error"]["code"] == "validation_error"

    # Corrupt artifact -> 503 model_artifact_load_error
    latest_file = models_dir / "model_forecast" / "random_forest" / "latest.json"
    latest_file.write_text("{corrupt", encoding="utf-8")
    r_corrupt = client.post(
        "/api/v1/forecast",
        json={
            "zone_id": "central_bengaluru",
            "source_type": "model_forecast",
            "model_name": "random_forest",
            "features": {"timestamp_utc": "2026-12-10T12:00:00Z", "pm2_5_current": 31.5},
        },
    )
    assert r_corrupt.status_code == 503
    assert r_corrupt.json()["error"]["code"] == "model_artifact_load_error"


def test_monitoring_endpoints_and_openapi_docs(tmp_path: Path) -> None:
    """Verify /api/v1/monitoring/* routes, missing-report 404s, CORS, and OpenAPI."""
    client, _, _, _ = _build_isolated_test_env(tmp_path)

    r_latest = client.get("/api/v1/monitoring/latest")
    assert r_latest.status_code == 200
    latest_body = r_latest.json()
    assert "ground_observation" in latest_body["reports"]
    assert "model_forecast" in latest_body["missing_sources"]

    r_ground = client.get("/api/v1/monitoring/latest/ground_observation")
    assert r_ground.status_code == 200
    assert r_ground.json()["data_sufficiency"]["status"] == "insufficient_data"

    # Missing report for model_forecast -> 404 monitoring_report_not_found
    r_missing_mon = client.get("/api/v1/monitoring/latest/model_forecast")
    assert r_missing_mon.status_code == 404
    assert r_missing_mon.json()["error"]["code"] == "monitoring_report_not_found"

    # Invalid source_type on monitoring -> 400
    r_bad_mon = client.get("/api/v1/monitoring/latest/invalid_type")
    assert r_bad_mon.status_code == 400

    r_hist = client.get("/api/v1/monitoring/history", params={"limit": 10})
    assert r_hist.status_code == 200
    assert r_hist.json()["count"] == 1

    # CORS configured for allowed origin without wildcard credentials
    r_cors_ok = client.get(
        "/api/v1/zones",
        headers={"Origin": "http://localhost:8501"},
    )
    assert r_cors_ok.headers.get("access-control-allow-origin") == "http://localhost:8501"
    assert r_cors_ok.headers.get("access-control-allow-credentials") is None

    r_cors_blocked = client.get(
        "/api/v1/zones",
        headers={"Origin": "https://untrusted.example"},
    )
    assert r_cors_blocked.headers.get("access-control-allow-origin") is None

    # OpenAPI / Swagger UI / ReDoc verification
    r_openapi = client.get("/openapi.json")
    assert r_openapi.status_code == 200
    schema = r_openapi.json()
    paths = set(schema["paths"].keys())
    for expected in (
        "/health",
        "/api/v1/health",
        "/api/v1/forecast/{zone}",
        "/api/v1/forecast",
        "/api/v1/models",
        "/api/v1/models/{source_type}",
        "/api/v1/models/{source_type}/{model_name}",
        "/api/v1/monitoring/latest",
        "/api/v1/monitoring/latest/{source_type}",
        "/api/v1/monitoring/history",
        "/api/v1/zones",
        "/api/v1/data/coverage",
    ):
        assert expected in paths

    assert client.get("/docs").status_code == 200
    assert client.get("/redoc").status_code == 200


def test_m12_model_governance_selection_blocking_and_coverage(tmp_path: Path) -> None:
    """Verify API blocks non-production artifacts unless evaluation_only=True and surfaces zone coverage."""
    import json

    from backend.app.models.artifacts import ModelArtifactStore
    from backend.app.models.trainer import ForecastTrainingPipeline, TrainingConfig

    client, models_dir, _, _ = _build_isolated_test_env(tmp_path)
    store = ModelArtifactStore(models_dir)
    pipeline = ForecastTrainingPipeline(artifact_store=store)

    df = _build_synthetic_feature_frame(
        hours=96,
        zones=("central_bengaluru", "hebbal"),
        source="openmeteo_air_quality",
        source_type="model_forecast",
    )
    pipeline.train_for_source_type(
        df,
        source_type="model_forecast",
        model_names=("linear_regression",),
        config=TrainingConfig(min_sufficient_hours=48, min_partition_rows=10, min_r2_samples=15),
    )

    # Mutate isolated test metadata for linear_regression so it clearly fails quality gate
    loaded_lr = store.load_artifact(
        source_type="model_forecast",
        model_name="linear_regression",
        version="latest",
    )
    lr_meta_file = loaded_lr.artifact_dir / "metadata.json"
    lr_meta = json.loads(lr_meta_file.read_text(encoding="utf-8"))
    lr_meta["evaluation_metrics"]["test"]["r2"] = -2.5
    lr_meta["evaluation_metrics"]["test"]["mae"] = 99.0
    lr_meta_file.write_text(json.dumps(lr_meta, indent=2), encoding="utf-8")

    # 1. Model catalog marks failed_quality_gate and preserves production_eligible=False + uncovered_zones
    r_lr_detail = client.get("/api/v1/models/model_forecast/linear_regression")
    assert r_lr_detail.status_code == 200
    lr_detail = r_lr_detail.json()
    assert lr_detail["quality_status"] == "failed_quality_gate"
    assert lr_detail["production_eligible"] is False
    assert "whitefield" in lr_detail["uncovered_zones"]

    # Explicit version lookup also enforces quality gate
    r_lr_ver = client.get(
        "/api/v1/models/model_forecast/linear_regression",
        params={"version": loaded_lr.model_version},
    )
    assert r_lr_ver.status_code == 200
    assert r_lr_ver.json()["quality_status"] == "failed_quality_gate"
    assert r_lr_ver.json()["production_eligible"] is False

    # 2. Default forecast without evaluation_only blocks insufficient/failed/benchmark artifacts
    r_block_get = client.get(
        "/api/v1/forecast/central_bengaluru",
        params={"source_type": "ground_observation", "model_name": "persistence"},
    )
    assert r_block_get.status_code == 422
    assert r_block_get.json()["error"]["code"] == "model_not_production_eligible"

    r_block_post = client.post(
        "/api/v1/forecast",
        json={
            "zone_id": "central_bengaluru",
            "source_type": "model_forecast",
            "model_name": "linear_regression",
            "features": {"timestamp_utc": "2026-12-10T12:00:00Z", "pm2_5_current": 30.0},
        },
    )
    assert r_block_post.status_code == 422
    assert r_block_post.json()["error"]["code"] == "model_not_production_eligible"

    # 3. Opting in with evaluation_only=True executes and emits uncovered-zone warning for whitefield
    r_eval_post = client.post(
        "/api/v1/forecast",
        json={
            "zone_id": "whitefield",
            "source_type": "model_forecast",
            "model_name": "linear_regression",
            "evaluation_only": True,
            "features": {"timestamp_utc": "2026-12-10T12:00:00Z", "pm2_5_current": 30.0},
        },
    )
    assert r_eval_post.status_code == 200
    eval_body = r_eval_post.json()
    assert eval_body["production_eligible"] is False
    assert eval_body["quality_status"] == "failed_quality_gate"
    assert eval_body["evaluation_only"] is True
    assert "whitefield" in eval_body["uncovered_zones"]
    assert any("whitefield" in w.lower() for w in eval_body["warnings"])
    assert any("evaluation_only" in w.lower() for w in eval_body["warnings"])

    # 4. Persistence baseline retraining (version/window mismatch) causes old RF candidate to fail closed!
    rf_loaded = store.load_artifact(
        source_type="model_forecast",
        model_name="random_forest",
        version="latest",
    )
    pers_loaded = store.load_artifact(
        source_type="model_forecast",
        model_name="persistence",
        version="latest",
    )
    pers_meta_file = pers_loaded.artifact_dir / "metadata.json"
    pers_meta = json.loads(pers_meta_file.read_text(encoding="utf-8"))
    # Simulate persistence retrained on a different window (so no saved persistence aligns with RF)
    pers_meta["data_time_range"] = {
        "start_utc": "2026-12-20T00:00:00+00:00",
        "end_utc": "2026-12-25T00:00:00+00:00",
    }
    pers_meta_file.write_text(json.dumps(pers_meta, indent=2), encoding="utf-8")

    r_rf_misaligned = client.get("/api/v1/models/model_forecast/random_forest")
    assert r_rf_misaligned.status_code == 200
    assert r_rf_misaligned.json()["quality_status"] == "failed_quality_gate"
    assert r_rf_misaligned.json()["production_eligible"] is False
    assert any("evaluation window" in r.lower() for r in r_rf_misaligned.json()["quality_reasons"])

    r_rf_blocked = client.post(
        "/api/v1/forecast",
        json={
            "zone_id": "hebbal",
            "source_type": "model_forecast",
            "model_name": "random_forest",
            "model_version": rf_loaded.model_version,
            "features": {"timestamp_utc": "2026-12-10T12:00:00Z", "pm2_5_current": 30.0},
        },
    )
    assert r_rf_blocked.status_code == 422
    assert r_rf_blocked.json()["error"]["code"] == "model_not_production_eligible"

    # Explicit evaluation_only still never flips production_eligible to True
    r_rf_eval = client.post(
        "/api/v1/forecast",
        json={
            "zone_id": "hebbal",
            "source_type": "model_forecast",
            "model_name": "random_forest",
            "model_version": rf_loaded.model_version,
            "evaluation_only": True,
            "features": {"timestamp_utc": "2026-12-10T12:00:00Z", "pm2_5_current": 30.0},
        },
    )
    assert r_rf_eval.status_code == 200
    assert r_rf_eval.json()["production_eligible"] is False
    assert r_rf_eval.json()["evaluation_only"] is True
