"""Page 1: AirPulse Overview dashboard matching the dark reference layout."""

from typing import Any

import streamlit as st

from frontend.components.charts import (
    build_bengaluru_zone_map,
    build_pm25_heatmap,
    build_pm25_trend_chart,
)
from frontend.components.metric_cards import (
    render_diagnostic_summary_card,
    render_environmental_subtiles,
    render_hero_pm25_card,
)
from frontend.components.status import render_empty_or_unavailable_card
from frontend.components.tables import render_zone_watchlist_card
from frontend.services.api_client import AirPulseAPIClient
from frontend.services.dashboard_service import (
    build_hourly_pm25_trend,
    build_zone_heatmap_matrix,
    build_zone_map_frame,
    extract_overview_kpis,
)
from frontend.styles.theme import PALETTE
from frontend.utils.html import render_card_header


def render_overview_page(
    *,
    client: AirPulseAPIClient,
    source_type: str,
    tz_mode: str,
    health_payload: dict[str, Any] | None,
) -> None:
    """Render the main AirPulse Overview page faithfully reflecting real backend data."""
    zones_res = client.get_zones()
    cov_res = client.get_data_coverage()
    obs_res = client.get_data_observations(source_type=source_type, limit_hours=48)
    mon_res = client.get_monitoring_latest(source_type=source_type)
    models_res = client.get_models(source_type=source_type)

    if not cov_res.ok and cov_res.error_code in ("api_unavailable", "api_timeout"):
        render_empty_or_unavailable_card(
            title="Backend Unavailable",
            reason=cov_res.error_message or "FastAPI backend could not be reached.",
            status_tag="unavailable",
            detail_lines=[
                f"Configured API URL: {client.base_url}",
                "Start FastAPI with: uvicorn backend.app.main:app --host 127.0.0.1 --port 8000",
            ],
        )
        return

    zones_payload = zones_res.data if zones_res.ok else None
    coverage_payload = cov_res.data if cov_res.ok else None
    observations_payload = obs_res.data if obs_res.ok else None
    monitoring_payload = mon_res.data if mon_res.ok else None
    models_payload = models_res.data if models_res.ok else None

    kpis = extract_overview_kpis(
        observations_payload=observations_payload,
        coverage_payload=coverage_payload,
        source_type=source_type,
    )
    map_df = build_zone_map_frame(
        zones_payload=zones_payload,
        observations_payload=observations_payload,
        coverage_payload=coverage_payload,
        source_type=source_type,
    )
    trend_df = build_hourly_pm25_trend(
        observations_payload=observations_payload,
        source_type=source_type,
    )
    heatmap_df = build_zone_heatmap_matrix(
        observations_payload=observations_payload,
        source_type=source_type,
        max_hours=14,
    )

    suff_block = (monitoring_payload or {}).get("data_sufficiency") or {}
    dq_block = (monitoring_payload or {}).get("data_quality") or {}
    cov_src = ((coverage_payload or {}).get("sources") or {}).get(source_type) or {}
    observed_hours = suff_block.get("observed_distinct_hours", cov_src.get("distinct_hours"))
    required_hours = suff_block.get("required_hours", 72)

    # Row 1: Map (left) + Live PM2.5 Snapshot hero panel (right)
    col_map, col_hero = st.columns([2.15, 1.0], gap="medium")
    with col_map:
        with st.container(border=True):
            render_card_header(
                "Bengaluru Zone Monitoring Map",
                meta=f"Approximate zone centroids · {source_type}",
            )
            if map_df.empty:
                st.info("Zone coordinates unavailable from backend.")
            else:
                st.plotly_chart(
                    build_bengaluru_zone_map(map_df, source_type=source_type, tz_mode=tz_mode),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )

    with col_hero:
        render_hero_pm25_card(
            kpis=kpis,
            sufficiency_status=suff_block.get("status") or (
                "sufficient" if (observed_hours or 0) >= (required_hours or 72) else "insufficient_data"
            ),
            observed_hours=observed_hours,
            required_hours=required_hours,
            tz_mode=tz_mode,
        )

    # Row 2: Environmental 4-tiles (left) + PM2.5 Trend curve (middle) + Diagnostics (right)
    col_env, col_trend, col_diag = st.columns([1.55, 1.05, 1.05], gap="medium")
    with col_env:
        render_environmental_subtiles(kpis=kpis, tz_mode=tz_mode)

    with col_trend:
        with st.container(border=True):
            render_card_header(
                "Recent PM2.5 Trend",
                meta="Mean across reporting zones",
            )
            st.plotly_chart(
                build_pm25_trend_chart(trend_df, source_type=source_type, tz_mode=tz_mode, height=195),
                use_container_width=True,
                config={"displayModeBar": False},
            )

    with col_diag:
        avail_models = (models_payload or {}).get("available_model_count", 0)
        prod_models = (models_payload or {}).get("production_eligible_count", 0)
        diag_rows = [
            (
                "⧖",
                "History Sufficiency",
                f"{observed_hours if observed_hours is not None else '?'}h / {required_hours}h required before evaluation",
                suff_block.get("status")
                or ("sufficient" if (observed_hours or 0) >= (required_hours or 72) else "insufficient_data"),
            ),
            (
                "◈",
                "Forecasting Models",
                f"{avail_models} saved artifact(s), {prod_models} production-eligible",
                (models_payload or {}).get("status", "no_artifacts"),
            ),
            (
                "✓",
                "Data Quality & Freshness",
                (
                    f"Quality={dq_block.get('status', 'not evaluated')} · "
                    f"DB={(health_payload or {}).get('components', {}).get('database', {}).get('status', 'unknown')}"
                ),
                dq_block.get("status") or "warning",
            ),
        ]
        render_diagnostic_summary_card(title="Platform Diagnostics", rows=diag_rows)

    # Row 3: Zone-by-hour heatmap (left) + Bengaluru Zone Watchlist (right)
    col_heat, col_watch = st.columns([1.15, 1.25], gap="medium")
    with col_heat:
        with st.container(border=True):
            render_card_header(
                "Hourly PM2.5 Matrix",
                meta="Blank cells = missing observations (never zero-filled)",
            )
            st.plotly_chart(
                build_pm25_heatmap(heatmap_df, height=290),
                use_container_width=True,
                config={"displayModeBar": False},
            )

    with col_watch:
        render_zone_watchlist_card(map_df, source_type=source_type, tz_mode=tz_mode)
