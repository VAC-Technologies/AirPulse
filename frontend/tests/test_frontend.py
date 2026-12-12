"""Automated unit and Streamlit AppTest tests for AirPulse M9 dashboard."""

import json
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from frontend.components.charts import (
    build_bengaluru_zone_map,
    build_coverage_comparison_chart,
    build_drift_psi_bar_chart,
    build_pm25_heatmap,
    build_pm25_trend_chart,
)
from frontend.services.api_client import AirPulseAPIClient
from frontend.services.dashboard_service import (
    build_hourly_pm25_trend,
    build_zone_heatmap_matrix,
    build_zone_map_frame,
    extract_overview_kpis,
)
from frontend.utils.data_validation import (
    SourceMixingError,
    assert_isolated_source_records,
    records_to_parameter_frame,
)
from frontend.utils.formatters import (
    format_metric_value,
    format_timestamp,
    source_display_name,
)


def _mock_transport(handlers):
    def _dispatch(request: httpx.Request) -> httpx.Response:
        key = (request.method, request.url.path)
        if key in handlers:
            status_code, payload = handlers[key]
            return httpx.Response(status_code, json=payload)
        return httpx.Response(404, json={"error": {"code": "not_found", "message": "Missing"}})

    return httpx.MockTransport(_dispatch)


def test_api_client_success_errors_timeout_and_unavailable() -> None:
    """Verify AirPulseAPIClient handles success, HTTP 404/503, timeouts, and offline state."""
    transport = _mock_transport(
        {
            ("GET", "/api/v1/health"): (
                200,
                {
                    "status": "healthy",
                    "application": "AirPulse",
                    "version": "0.1.0",
                    "environment": "test",
                    "checked_at_utc": "2026-12-10T16:00:00Z",
                    "components": {"database": {"status": "healthy", "details": {}}},
                },
            ),
            ("GET", "/api/v1/forecast/central_bengaluru"): (
                404,
                {
                    "error": {
                        "code": "model_artifact_not_found",
                        "message": "No trained artifact exists for ground_observation.",
                        "status_code": 404,
                    }
                },
            ),
        }
    )
    client = AirPulseAPIClient(base_url="http://testserver", transport=transport)

    h_res = client.get_health()
    assert h_res.ok is True
    assert h_res.data["status"] == "healthy"
    assert h_res.retrieved_at_utc

    f_res = client.get_zone_forecast(
        zone_id="central_bengaluru",
        source_type="ground_observation",
        model_name="random_forest",
    )
    assert f_res.ok is False
    assert f_res.status_code == 404
    assert f_res.error_code == "model_artifact_not_found"
    assert "No trained artifact" in f_res.error_message

    def _timeout(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    t_client = AirPulseAPIClient(
        base_url="http://testserver",
        timeout_seconds=1.5,
        transport=httpx.MockTransport(_timeout),
    )
    t_res = t_client.get_health()
    assert t_res.ok is False
    assert t_res.error_code == "api_timeout"

    def _connect_err(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    c_client = AirPulseAPIClient(
        base_url="http://127.0.0.1:9999",
        transport=httpx.MockTransport(_connect_err),
    )
    c_res = c_client.get_zones()
    assert c_res.ok is False
    assert c_res.error_code == "api_unavailable"
    assert "127.0.0.1:9999" in c_res.error_message

    def _bad_json(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="<html>bad gateway</html>")

    j_client = AirPulseAPIClient(
        base_url="http://testserver",
        transport=httpx.MockTransport(_bad_json),
    )
    j_res = j_client.get_health()
    assert j_res.ok is False
    assert j_res.error_code == "invalid_json_response"


def test_formatters_missing_data_and_timestamps() -> None:
    """Missing values must never format as zero; timestamps convert accurately."""
    assert format_metric_value(None, unit="ug/m3") == "Not available"
    assert format_metric_value(float("nan"), unit="ug/m3") == "Not available"
    assert format_metric_value(True, unit="ug/m3") == "Not available"
    assert format_metric_value(0.0, unit="ug/m3", decimals=1) == "0.0 ug/m3"
    assert format_metric_value(42.37, unit="ug/m3", decimals=1) == "42.4 ug/m3"

    assert format_timestamp(None) == "Not yet collected"
    assert format_timestamp("") == "Not yet collected"
    assert format_timestamp("2026-12-10T12:00:00Z", tz_mode="IST") == "2026-12-10 17:30 IST"
    assert format_timestamp("2026-12-10T12:00:00Z", tz_mode="UTC") == "2026-12-10 12:00 UTC"

    assert "OpenAQ" in source_display_name("ground_observation")
    assert "Open-Meteo" in source_display_name("model_forecast")


def test_source_separation_and_dashboard_data_shaping() -> None:
    """Mixed ground and model records fail loudly; empty/missing inputs stay safe."""
    mixed_records = [
        {
            "zone_id": "hebbal",
            "zone_name": "Hebbal",
            "hour_utc": "2026-12-10T10:00:00Z",
            "parameter": "pm2_5",
            "avg_value": 45.0,
            "unit": "ug/m3",
            "source": "openaq",
            "source_type": "ground_observation",
        },
        {
            "zone_id": "hebbal",
            "zone_name": "Hebbal",
            "hour_utc": "2026-12-10T10:00:00Z",
            "parameter": "pm2_5",
            "avg_value": 28.0,
            "unit": "ug/m3",
            "source": "openmeteo_air_quality",
            "source_type": "model_forecast",
        },
    ]
    with pytest.raises(SourceMixingError):
        assert_isolated_source_records(mixed_records, expected_source_type="ground_observation")
    with pytest.raises(SourceMixingError):
        records_to_parameter_frame(
            mixed_records,
            parameter="pm2_5",
            expected_source_type="ground_observation",
        )

    # Empty payloads produce None KPIs rather than zeros
    empty_kpis = extract_overview_kpis(
        observations_payload=None,
        coverage_payload=None,
        source_type="ground_observation",
    )
    assert empty_kpis["latest_pm2_5"] is None
    assert empty_kpis["bengaluru_zone_mean_pm2_5"] is None
    assert empty_kpis["covered_zones_count"] is None

    # Valid populated transformation
    zones_payload = {
        "zones": [
            {"zone_id": "hebbal", "name": "Hebbal", "latitude": 13.0358, "longitude": 77.5970},
            {"zone_id": "whitefield", "name": "Whitefield", "latitude": 12.9698, "longitude": 77.7500},
        ]
    }
    coverage_payload = {
        "total_configured_zones": 2,
        "sources": {
            "ground_observation": {
                "covered_zones_count": 1,
                "distinct_hours": 2,
                "latest_utc": "2026-12-10T11:00:00Z",
                "by_zone": {
                    "hebbal": {"distinct_pm25_hours": 2, "hourly_pm25_rows": 2},
                    "whitefield": {"distinct_pm25_hours": 0, "hourly_pm25_rows": 0},
                },
            }
        },
    }
    observations_payload = {
        "sources": {
            "ground_observation": {
                "latest_observation_utc": "2026-12-10T11:00:00Z",
                "latest_by_zone": {
                    "hebbal": {
                        "pm2_5": {
                            "zone_id": "hebbal",
                            "zone_name": "Hebbal",
                            "hour_utc": "2026-12-10T11:00:00Z",
                            "parameter": "pm2_5",
                            "avg_value": 52.4,
                            "unit": "ug/m3",
                            "source": "openaq",
                            "source_type": "ground_observation",
                        },
                        "pm10": None,
                    },
                    "whitefield": {"pm2_5": None, "pm10": None},
                },
                "hourly_series": [
                    {
                        "zone_id": "hebbal",
                        "zone_name": "Hebbal",
                        "hour_utc": "2026-12-10T10:00:00Z",
                        "parameter": "pm2_5",
                        "avg_value": 44.0,
                        "unit": "ug/m3",
                        "source": "openaq",
                        "source_type": "ground_observation",
                    },
                    {
                        "zone_id": "hebbal",
                        "zone_name": "Hebbal",
                        "hour_utc": "2026-12-10T11:00:00Z",
                        "parameter": "pm2_5",
                        "avg_value": 52.4,
                        "unit": "ug/m3",
                        "source": "openaq",
                        "source_type": "ground_observation",
                    },
                ],
            }
        },
        "weather_latest_by_zone": {},
    }

    kpis = extract_overview_kpis(
        observations_payload=observations_payload,
        coverage_payload=coverage_payload,
        source_type="ground_observation",
    )
    assert kpis["bengaluru_zone_mean_pm2_5"] == 52.4
    assert kpis["covered_zones_count"] == 1
    assert kpis["latest_pm10"] is None

    map_df = build_zone_map_frame(
        zones_payload=zones_payload,
        observations_payload=observations_payload,
        coverage_payload=coverage_payload,
        source_type="ground_observation",
    )
    assert len(map_df) == 2
    assert map_df.loc[map_df["zone_id"] == "whitefield", "has_data"].iloc[0] == False  # noqa: E712
    assert pd.isna(map_df.loc[map_df["zone_id"] == "whitefield", "latest_pm2_5"].iloc[0])

    trend_df = build_hourly_pm25_trend(
        observations_payload=observations_payload,
        source_type="ground_observation",
    )
    assert len(trend_df) == 2
    heat_df = build_zone_heatmap_matrix(
        observations_payload=observations_payload,
        source_type="ground_observation",
    )
    assert heat_df.shape == (1, 2)

    # Chart builders render cleanly on both populated and empty inputs
    assert build_bengaluru_zone_map(map_df, source_type="ground_observation").data
    assert build_pm25_trend_chart(trend_df, source_type="ground_observation").data
    assert build_pm25_heatmap(heat_df).data
    assert build_pm25_trend_chart(pd.DataFrame(), source_type="ground_observation").layout.annotations
    assert build_drift_psi_bar_chart({}, psi_warning=0.1, psi_critical=0.25).layout.annotations
    assert build_coverage_comparison_chart(coverage_payload).data


def test_streamlit_app_renders_all_pages_and_unavailable_states(monkeypatch) -> None:
    """Verify frontend/app.py navigates all 6 pages cleanly with mocked backend responses."""
    zones = [
        {
            "zone_id": "central_bengaluru",
            "name": "Central Bengaluru",
            "latitude": 12.9716,
            "longitude": 77.5946,
            "city": "Bengaluru",
            "state": "Karnataka",
            "country": "India",
            "timezone": "Asia/Kolkata",
        },
        {
            "zone_id": "whitefield",
            "name": "Whitefield",
            "latitude": 12.9698,
            "longitude": 77.7500,
            "city": "Bengaluru",
            "state": "Karnataka",
            "country": "India",
            "timezone": "Asia/Kolkata",
        },
    ]

    def _fake_request(self, method, path, *, params=None, json_body=None):  # noqa: ARG001
        from frontend.services.api_client import APIResult

        if path == "/api/v1/health":
            return APIResult(
                True,
                200,
                {
                    "status": "healthy",
                    "application": "AirPulse",
                    "version": "0.1.0",
                    "environment": "test",
                    "checked_at_utc": "2026-12-10T16:00:00Z",
                    "components": {"database": {"status": "healthy", "details": {}}},
                },
                None,
                None,
                "2026-12-10T16:00:00Z",
            )
        if path == "/api/v1/zones":
            return APIResult(
                True,
                200,
                {"count": 2, "coordinate_note": "Approx centroids", "zones": zones},
                None,
                None,
                "2026-12-10T16:00:00Z",
            )
        if path == "/api/v1/data/coverage":
            return APIResult(
                True,
                200,
                {
                    "evaluated_at_utc": "2026-12-10T16:00:00Z",
                    "total_configured_zones": 2,
                    "sources": {
                        "ground_observation": {
                            "source_type": "ground_observation",
                            "sources_present": ["openaq"],
                            "total_pm25_rows": 2,
                            "distinct_hours": 2,
                            "earliest_utc": "2026-12-10T10:00:00Z",
                            "latest_utc": "2026-12-10T11:00:00Z",
                            "covered_zones_count": 1,
                            "uncovered_zones": ["whitefield"],
                            "by_zone": {
                                "central_bengaluru": {
                                    "zone_id": "central_bengaluru",
                                    "zone_name": "Central Bengaluru",
                                    "hourly_pm25_rows": 2,
                                    "distinct_pm25_hours": 2,
                                    "earliest_pm25_utc": "2026-12-10T10:00:00Z",
                                    "latest_pm25_utc": "2026-12-10T11:00:00Z",
                                    "has_pm25_coverage": True,
                                },
                                "whitefield": {
                                    "zone_id": "whitefield",
                                    "zone_name": "Whitefield",
                                    "hourly_pm25_rows": 0,
                                    "distinct_pm25_hours": 0,
                                    "earliest_pm25_utc": None,
                                    "latest_pm25_utc": None,
                                    "has_pm25_coverage": False,
                                },
                            },
                        },
                        "model_forecast": {
                            "source_type": "model_forecast",
                            "sources_present": ["openmeteo_air_quality"],
                            "total_pm25_rows": 2,
                            "distinct_hours": 2,
                            "earliest_utc": "2026-12-10T10:00:00Z",
                            "latest_utc": "2026-12-10T11:00:00Z",
                            "covered_zones_count": 2,
                            "uncovered_zones": [],
                            "by_zone": {
                                "central_bengaluru": {
                                    "zone_id": "central_bengaluru",
                                    "zone_name": "Central Bengaluru",
                                    "hourly_pm25_rows": 1,
                                    "distinct_pm25_hours": 1,
                                    "latest_pm25_utc": "2026-12-10T11:00:00Z",
                                    "has_pm25_coverage": True,
                                },
                                "whitefield": {
                                    "zone_id": "whitefield",
                                    "zone_name": "Whitefield",
                                    "hourly_pm25_rows": 1,
                                    "distinct_pm25_hours": 1,
                                    "latest_pm25_utc": "2026-12-10T11:00:00Z",
                                    "has_pm25_coverage": True,
                                },
                            },
                        },
                    },
                    "weather_coverage": {"sources": []},
                },
                None,
                None,
                "2026-12-10T16:00:00Z",
            )
        if path == "/api/v1/data/observations":
            return APIResult(
                True,
                200,
                {
                    "retrieved_at_utc": "2026-12-10T16:00:00Z",
                    "sources": {"ground_observation": {"latest_by_zone": {}, "hourly_series": []}},
                    "weather_latest_by_zone": {},
                    "weather_hourly_series": [],
                },
                None,
                None,
                "2026-12-10T16:00:00Z",
            )
        if path.startswith("/api/v1/models"):
            return APIResult(
                True,
                200,
                {
                    "source_type": "ground_observation",
                    "status": "no_artifacts",
                    "models_dir": "models",
                    "available_model_count": 0,
                    "production_eligible_count": 0,
                    "unhealthy_model_count": 0,
                    "degradation_status": "undetermined_insufficient_ground_truth",
                    "models": {},
                },
                None,
                None,
                "2026-12-10T16:00:00Z",
            )
        if path.startswith("/api/v1/monitoring/latest"):
            return APIResult(
                True,
                200,
                {
                    "monitoring_timestamp_utc": "2026-12-10T16:00:00Z",
                    "source_type": "ground_observation",
                    "overall_status": "insufficient_data",
                    "accuracy_evaluation_status": "insufficient_ground_truth_history",
                    "data_sufficiency": {
                        "status": "insufficient_data",
                        "observed_distinct_hours": 43,
                        "required_hours": 72,
                        "valid_target_rows": 265,
                    },
                    "data_quality": {"status": "warning", "total_rows": 295, "duplicate_row_count": 0, "negative_pm25_count": 0, "uncovered_zones": ["whitefield"]},
                    "drift": {"status": "insufficient_data", "reference_rows": 166, "current_rows": 129, "feature_reports": {}, "warnings": []},
                    "prediction_health": {"status": "no_predictions", "prediction_count": 0, "invalid_count": 0, "negative_count": 0},
                    "model_health": {"status": "no_artifacts", "available_model_count": 0, "production_eligible_count": 0, "degradation_status": "undetermined_insufficient_ground_truth", "models": {}},
                    "zones": {},
                    "warnings": ["Insufficient history (<72h)."],
                    "recommendations": ["Continue collection."],
                },
                None,
                None,
                "2026-12-10T16:00:00Z",
            )
        if path == "/api/v1/monitoring/history":
            return APIResult(True, 200, {"count": 0, "reports": []}, None, None, "2026-12-10T16:00:00Z")
        if path.startswith("/api/v1/forecast"):
            return APIResult(
                False,
                404,
                None,
                "model_artifact_not_found",
                "No trained artifact exists.",
                "2026-12-10T16:00:00Z",
            )
        return APIResult(False, 404, None, "not_found", "Missing", "2026-12-10T16:00:00Z")

    monkeypatch.setattr(AirPulseAPIClient, "_request", _fake_request)

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception

    # Overview (page 1) also renders exactly one visible footer and zero indented raw HTML leaks
    overview_footers = [m.value for m in at.markdown if 'class="ap-footer"' in m.value]
    assert len(overview_footers) == 1
    assert "Powered by" in overview_footers[0]
    assert "VAC Technologies" in overview_footers[0]

    # Navigate across all 5 remaining pages cleanly
    for nav_key in (
        "nav_zone_explorer",
        "nav_forecasting",
        "nav_model_monitoring",
        "nav_data_coverage",
        "nav_about",
    ):
        btn = [b for b in at.sidebar.button if b.key == nav_key][0]
        btn.click().run()
        assert not at.exception
        if nav_key == "nav_forecasting":
            # Click Generate forecast button -> triggers honest 404 unavailable card without crash
            gen_btn = [b for b in at.button if "Generate +3h" in b.label][0]
            gen_btn.click().run()
            assert not at.exception

        # Verify exactly one "Powered by" footer appears on every page and no indented raw HTML code blocks
        footer_blocks = [m.value for m in at.markdown if 'class="ap-footer"' in m.value]
        assert len(footer_blocks) == 1
        assert "Powered by" in footer_blocks[0]
        assert "VAC Technologies" in footer_blocks[0]
        for md_block in at.markdown:
            for line in md_block.value.splitlines():
                assert not line.startswith("    <div"), f"Indented raw HTML leak in markdown: {line!r}"
                assert not line.startswith("    <span"), f"Indented raw HTML leak in markdown: {line!r}"


def test_clean_html_strips_indented_lines() -> None:
    """Verify clean_html removes CommonMark 4-space code-block indentation on nested HTML."""
    from frontend.utils.html import clean_html

    raw = """
    <div class="ap-card">
        <div class="ap-subtile-grid">
            <div class="ap-subtile"><span>OK</span></div>
        </div>
    </div>
    """
    cleaned = clean_html(raw)
    assert cleaned
    for line in cleaned.splitlines():
        assert not line.startswith(" ")
        assert not line.startswith("\t")


def test_official_branding_assets_exist_and_encode_cleanly(tmp_path) -> None:
    """Verify official JPEG assets, transparent symbol PNG extraction, and missing fallback."""
    import base64
    from io import BytesIO
    from PIL import Image

    from frontend.components.branding import (
        AIRPULSE_LOGO_PATH,
        VAC_LOGO_PATH,
        VAC_WEBSITE_URL,
        load_logo_data_uri,
        load_transparent_symbol_data_uri,
        load_transparent_vac_logo_data_uri,
    )

    assert AIRPULSE_LOGO_PATH.name == "airpulse-logo.jpeg"
    assert VAC_LOGO_PATH.name == "vac-technologies-logo.jpeg"
    assert VAC_WEBSITE_URL == "https://vac-technologies-website-qwk4.vercel.app/"
    assert AIRPULSE_LOGO_PATH.is_file()
    assert VAC_LOGO_PATH.is_file()

    airpulse_uri = load_logo_data_uri(str(AIRPULSE_LOGO_PATH.resolve()))
    vac_uri = load_logo_data_uri(str(VAC_LOGO_PATH.resolve()))
    assert airpulse_uri is not None and airpulse_uri.startswith("data:image/jpeg;base64,")
    assert vac_uri is not None and vac_uri.startswith("data:image/jpeg;base64,")

    symbol_uri = load_transparent_symbol_data_uri(str(AIRPULSE_LOGO_PATH.resolve()))
    assert symbol_uri is not None and symbol_uri.startswith("data:image/png;base64,")
    raw_png = base64.b64decode(symbol_uri.split(",", 1)[1])
    with Image.open(BytesIO(raw_png)) as sym_img:
        assert sym_img.mode == "RGBA"
        assert sym_img.getpixel((0, 0))[3] == 0
        assert sym_img.getchannel("A").getextrema() == (0, 255)

    vac_png_uri = load_transparent_vac_logo_data_uri(str(VAC_LOGO_PATH.resolve()))
    assert vac_png_uri is not None and vac_png_uri.startswith("data:image/png;base64,")
    raw_vac_png = base64.b64decode(vac_png_uri.split(",", 1)[1])
    with Image.open(BytesIO(raw_vac_png)) as vac_img:
        assert vac_img.mode == "RGBA"
        assert vac_img.getpixel((0, 0))[3] == 0
        assert vac_img.getchannel("A").getextrema() == (0, 255)

    assert load_logo_data_uri(str(tmp_path / "does-not-exist.jpeg")) is None
    assert load_transparent_symbol_data_uri(str(tmp_path / "does-not-exist.jpeg")) is None
    assert load_transparent_vac_logo_data_uri(str(tmp_path / "does-not-exist.jpeg")) is None


def test_sidebar_branding_and_footer_render_in_apptest(monkeypatch) -> None:
    """Verify transparent JPEG sidebar emblem, responsive sidebar CSS, and visible VAC footer."""
    from frontend.services.api_client import APIResult, AirPulseAPIClient

    def _minimal_request(self, method, path, *, params=None, json_body=None):  # noqa: ARG001
        if path == "/api/v1/health":
            return APIResult(
                True,
                200,
                {
                    "status": "healthy",
                    "application": "AirPulse",
                    "version": "0.1.0",
                    "environment": "test",
                    "checked_at_utc": "2026-12-10T16:00:00Z",
                    "components": {"database": {"status": "healthy", "details": {}}},
                },
                None,
                None,
                "2026-12-10T16:00:00Z",
            )
        if path == "/api/v1/zones":
            return APIResult(True, 200, {"count": 0, "zones": []}, None, None, "2026-12-10T16:00:00Z")
        return APIResult(False, 404, None, "not_found", "Missing", "2026-12-10T16:00:00Z")

    monkeypatch.setattr(AirPulseAPIClient, "_request", _minimal_request)
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception

    sidebar_html = "\n".join(m.value for m in at.sidebar.markdown)
    assert "ap-sidebar-logo-symbol" in sidebar_html
    assert "data:image/png;base64," in sidebar_html
    assert "Bengaluru MLOps Platform" in sidebar_html
    assert "<svg" not in sidebar_html
    assert "ap-sidebar-logo-frame" not in sidebar_html

    css_blocks = [m.value for m in at.markdown if m.value.startswith("<style>")]
    assert len(css_blocks) == 1
    assert '[data-testid="stAppDeployButton"]' in css_blocks[0]
    assert '[data-testid="stDecoration"]' in css_blocks[0]
    assert 'section[data-testid="stSidebar"][aria-expanded="true"]' in css_blocks[0]
    assert 'section[data-testid="stSidebar"][aria-expanded="false"]' in css_blocks[0]
    assert 'section[data-testid="stMain"]' in css_blocks[0]
    assert "footer:not(.ap-footer)" in css_blocks[0]
    assert "border-bottom: none;" in css_blocks[0]

    header_blocks = [m.value for m in at.markdown if "Retrieved:" in m.value]
    assert len(header_blocks) == 1
    assert "border-bottom" not in header_blocks[0]

    footer_html = [m.value for m in at.markdown if 'class="ap-footer"' in m.value]
    assert len(footer_html) == 1
    f_markup = footer_html[0]
    assert '<div class="ap-footer"' in f_markup
    assert "Powered by" in f_markup
    assert "ap-footer-logo-frame" not in f_markup
    assert "ap-footer-logo-img" in f_markup
    assert "data:image/png;base64," in f_markup
    assert 'href="https://vac-technologies-website-qwk4.vercel.app/"' in f_markup
    assert 'target="_blank"' in f_markup
    assert 'rel="noopener noreferrer"' in f_markup
    assert '<span class="ap-footer-powered">Powered by</span>\n<a ' in f_markup
    assert "height: 32px;" in css_blocks[0]


def test_m12_dashboard_governance_badges_coverage_and_eval_toggle(monkeypatch) -> None:
    """Verify M12 governance badges, evaluation_only forwarding, metrics, and uncovered-zone warning."""
    from frontend.services.api_client import APIResult, AirPulseAPIClient
    from frontend.styles.theme import STATUS_BADGE_MAP

    for expected_key in (
        "validated_production",
        "early_pilot",
        "failed_quality_gate",
        "benchmark_only",
    ):
        assert expected_key in STATUS_BADGE_MAP

    captured_calls: list[tuple[str, str, dict | None, dict | None]] = []

    def _mock_request(self, method, path, *, params=None, json_body=None):  # noqa: ARG001
        captured_calls.append((method, path, params, json_body))
        if path == "/api/v1/health":
            return APIResult(
                True,
                200,
                {
                    "status": "healthy",
                    "application": "AirPulse",
                    "version": "0.1.0",
                    "environment": "test",
                    "checked_at_utc": "2026-12-12T16:00:00Z",
                    "components": {"database": {"status": "healthy", "details": {}}},
                },
                None,
                None,
                "2026-12-12T16:00:00Z",
            )
        if path == "/api/v1/zones":
            return APIResult(
                True,
                200,
                {
                    "count": 2,
                    "zones": [
                        {"zone_id": "hebbal", "name": "Hebbal", "latitude": 13.03, "longitude": 77.59},
                        {"zone_id": "whitefield", "name": "Whitefield", "latitude": 12.97, "longitude": 77.75},
                    ],
                },
                None,
                None,
                "2026-12-12T16:00:00Z",
            )
        if path.startswith("/api/v1/models/"):
            return APIResult(
                True,
                200,
                {
                    "source_type": "ground_observation",
                    "status": "early_pilot",
                    "available_model_count": 3,
                    "production_eligible_count": 0,
                    "models": {
                        "random_forest": {
                            "artifact_exists": True,
                            "load_succeeded": True,
                            "production_eligible": False,
                            "pilot_eligible": True,
                            "quality_status": "early_pilot",
                            "quality_reasons": ["Validation R2 (-0.0064) <= 0.0."],
                            "model_version": "v20261212T151134Z_9ceb74dc",
                            "training_timestamp_utc": "2026-12-12T15:11:34Z",
                            "zones_trained": ["hebbal"],
                            "uncovered_zones": ["whitefield"],
                            "evaluation_metrics": {
                                "validation": {"mae": 8.5558, "rmse": 12.4, "r2": -0.0064},
                                "test": {"mae": 8.8542, "rmse": 12.1, "r2": 0.3826},
                            },
                        }
                    },
                },
                None,
                None,
                "2026-12-12T16:00:00Z",
            )
        if path.startswith("/api/v1/monitoring/latest/"):
            return APIResult(
                True,
                200,
                {"data_sufficiency": {"observed_distinct_hours": 100, "required_hours": 72}},
                None,
                None,
                "2026-12-12T16:00:00Z",
            )
        return APIResult(False, 404, None, "not_found", "Missing", "2026-12-12T16:00:00Z")

    monkeypatch.setattr(AirPulseAPIClient, "_request", _mock_request)

    client = AirPulseAPIClient(base_url="http://testserver")
    client.get_zone_forecast(
        zone_id="hebbal",
        source_type="ground_observation",
        model_name="random_forest",
        evaluation_only=True,
    )
    client.post_forecast(
        zone_id="hebbal",
        source_type="ground_observation",
        model_name="random_forest",
        features={"timestamp_utc": "2026-12-12T12:00:00Z", "pm2_5_current": 30.0},
        evaluation_only=True,
    )
    assert captured_calls[0][2]["evaluation_only"] == "true"
    assert captured_calls[1][3]["evaluation_only"] is True

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception
    [b for b in at.sidebar.button if b.key == "nav_forecasting"][0].click().run()
    assert not at.exception

    all_html = "\n".join(m.value for m in at.markdown)
    assert "Early Pilot" in all_html
    assert "8.56" in all_html
    assert "8.85" in all_html
    assert "v20261212T151134Z_9ceb74dc" in all_html
    assert any("whitefield" in str(w.value).lower() for w in at.warning)
    assert any("evaluation_only" in cb.label for cb in at.checkbox)
    # Standby card with zero production-eligible models must NOT display a Healthy badge
    standby_cards = [m.value for m in at.markdown if "Forecast Standby" in m.value]
    assert len(standby_cards) == 1
    assert ">Healthy<" not in standby_cards[0]
    assert "Early Pilot" in standby_cards[0]


def test_m12_1_forecasting_standby_benchmark_and_422_gate_message(monkeypatch) -> None:
    """Verify standby card never claims Healthy without production models and 422 message is accurate."""
    from frontend.services.api_client import APIResult, AirPulseAPIClient

    def _mock_request(self, method, path, *, params=None, json_body=None):  # noqa: ARG001
        if path == "/api/v1/health":
            return APIResult(
                True,
                200,
                {
                    "status": "healthy",
                    "application": "AirPulse",
                    "version": "0.1.0",
                    "environment": "test",
                    "checked_at_utc": "2026-12-12T16:00:00Z",
                    "components": {"database": {"status": "healthy", "details": {}}},
                },
                None,
                None,
                "2026-12-12T16:00:00Z",
            )
        if path == "/api/v1/zones":
            return APIResult(
                True,
                200,
                {
                    "count": 1,
                    "zones": [
                        {"zone_id": "hebbal", "name": "Hebbal", "latitude": 13.03, "longitude": 77.59}
                    ],
                },
                None,
                None,
                "2026-12-12T16:00:00Z",
            )
        if path.startswith("/api/v1/models"):
            return APIResult(
                True,
                200,
                {
                    "source_type": "ground_observation",
                    "status": "unvalidated_artifacts",
                    "available_model_count": 2,
                    "production_eligible_count": 0,
                    "models": {
                        "persistence": {
                            "artifact_exists": True,
                            "load_succeeded": True,
                            "production_eligible": False,
                            "pilot_eligible": False,
                            "quality_status": "benchmark_only",
                            "quality_reasons": ["Persistence is benchmark reference only."],
                            "model_version": "v_pers",
                            "training_timestamp_utc": "2026-12-12T15:11:34Z",
                            "zones_trained": ["hebbal"],
                            "uncovered_zones": [],
                            "evaluation_metrics": {"validation": {}, "test": {}},
                        }
                    },
                },
                None,
                None,
                "2026-12-12T16:00:00Z",
            )
        if path.startswith("/api/v1/monitoring/latest"):
            return APIResult(
                True,
                200,
                {"data_sufficiency": {"observed_distinct_hours": 100, "required_hours": 72}},
                None,
                None,
                "2026-12-12T16:00:00Z",
            )
        if path.startswith("/api/v1/forecast"):
            return APIResult(
                False,
                422,
                None,
                "model_not_production_eligible",
                "Model 'random_forest' is 'early_pilot' and not production eligible.",
                "2026-12-12T16:00:00Z",
            )
        return APIResult(False, 404, None, "not_found", "Missing", "2026-12-12T16:00:00Z")

    monkeypatch.setattr(AirPulseAPIClient, "_request", _mock_request)
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception
    [b for b in at.sidebar.button if b.key == "nav_forecasting"][0].click().run()
    assert not at.exception

    standby_cards = [m.value for m in at.markdown if "Forecast Standby" in m.value]
    assert len(standby_cards) == 1
    assert ">Healthy<" not in standby_cards[0]
    assert "Benchmark Only" in standby_cards[0]

    gen_btn = [b for b in at.button if "Generate +3h" in b.label][0]
    gen_btn.click().run()
    assert not at.exception

    gate_cards = [m.value for m in at.markdown if "Model Blocked by Production Quality Gate" in m.value]
    assert len(gate_cards) == 1
    assert "sufficiency threshold" not in gate_cards[0]
    assert "production quality gates" in gate_cards[0]
