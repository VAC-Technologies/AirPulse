"""Page 5: Bengaluru Zones and Source-Separated Data Coverage."""

import pandas as pd
import streamlit as st

from frontend.components.charts import build_coverage_comparison_chart
from frontend.components.status import render_empty_or_unavailable_card
from frontend.styles.theme import PALETTE
from frontend.utils.formatters import format_timestamp
from frontend.utils.html import render_card_header, render_html


def render_data_coverage_page(
    *,
    client,
    tz_mode: str,
) -> None:
    """Display configured Bengaluru zones and exact source-separated Gold coverage."""
    zones_res = client.get_zones()
    cov_res = client.get_data_coverage()

    if not cov_res.ok or not cov_res.data:
        render_empty_or_unavailable_card(
            title="Data Coverage Unavailable",
            reason=cov_res.error_message or "Unable to retrieve Gold coverage from backend.",
            status_tag="unavailable",
        )
        return

    cov = cov_res.data
    sources = cov.get("sources") or {}
    g_src = sources.get("ground_observation") or {}
    m_src = sources.get("model_forecast") or {}
    w_sources = ((cov.get("weather_coverage") or {}).get("sources") or [])

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        render_html(
            f"""
            <div class="ap-card">
              <div class="ap-card-header">
                <span class="ap-card-title">Ground Observations (OpenAQ)</span>
                <span class="ap-card-meta" style="color:{PALETTE["accent_ground"]};">ground_observation</span>
              </div>
              <div style="font-size:1.4rem; font-weight:700;">{g_src.get("distinct_hours", 0)} distinct hours</div>
              <div style="font-size:0.8rem; color:{PALETTE["text_secondary"]}; margin-top:4px;">
                Rows: {g_src.get("total_pm25_rows", 0)} · Zones: {g_src.get("covered_zones_count", 0)} / {cov.get("total_configured_zones", 10)}
              </div>
              <div style="font-size:0.75rem; color:{PALETTE["text_muted"]}; margin-top:6px;">
                Latest Obs: {format_timestamp(g_src.get("latest_utc"), tz_mode=tz_mode)}<br>
                Uncovered: {', '.join(g_src.get("uncovered_zones") or []) or 'none'}
              </div>
            </div>
            """
        )
    with c2:
        render_html(
            f"""
            <div class="ap-card">
              <div class="ap-card-header">
                <span class="ap-card-title">Modelled AQ (Open-Meteo AQ)</span>
                <span class="ap-card-meta" style="color:{PALETTE["accent_model"]};">model_forecast</span>
              </div>
              <div style="font-size:1.4rem; font-weight:700;">{m_src.get("distinct_hours", 0)} distinct hours</div>
              <div style="font-size:0.8rem; color:{PALETTE["text_secondary"]}; margin-top:4px;">
                Rows: {m_src.get("total_pm25_rows", 0)} · Zones: {m_src.get("covered_zones_count", 0)} / {cov.get("total_configured_zones", 10)}
              </div>
              <div style="font-size:0.75rem; color:{PALETTE["text_muted"]}; margin-top:6px;">
                Latest Obs: {format_timestamp(m_src.get("latest_utc"), tz_mode=tz_mode)}<br>
                Uncovered: {', '.join(m_src.get("uncovered_zones") or []) or 'none'}
              </div>
            </div>
            """
        )
    with c3:
        w_info = w_sources[0] if w_sources else {}
        render_html(
            f"""
            <div class="ap-card">
              <div class="ap-card-header">
                <span class="ap-card-title">Weather Data (Open-Meteo)</span>
                <span class="ap-card-meta" style="color:{PALETTE["accent_weather"]};">model_forecast</span>
              </div>
              <div style="font-size:1.4rem; font-weight:700;">{w_info.get("distinct_hours", 0)} distinct hours</div>
              <div style="font-size:0.8rem; color:{PALETTE["text_secondary"]}; margin-top:4px;">
                Total Weather Rows: {w_info.get("total_rows", 0)} · Zones: {w_info.get("zones_covered", 0)} / 10
              </div>
              <div style="font-size:0.75rem; color:{PALETTE["text_muted"]}; margin-top:6px;">
                Latest Weather Obs: {format_timestamp(w_info.get("latest_utc"), tz_mode=tz_mode)}<br>
                Last Collection Health Report: {format_timestamp(cov.get("latest_collection_health_report_utc"), tz_mode=tz_mode)}
              </div>
            </div>
            """
        )

    with st.container(border=True):
        render_card_header(
            "Observed PM2.5 Hours per Bengaluru Zone (Source Comparison)",
            meta="Observation timestamps are independent of polling interval",
        )
        st.plotly_chart(
            build_coverage_comparison_chart(cov, height=310),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    g_zones = g_src.get("by_zone") or {}
    m_zones = m_src.get("by_zone") or {}
    table_rows = []
    for zid in sorted(set(g_zones.keys()) | set(m_zones.keys())):
        gz = g_zones.get(zid) or {}
        mz = m_zones.get(zid) or {}
        table_rows.append(
            {
                "Zone ID": zid,
                "Zone Name": gz.get("zone_name") or mz.get("zone_name") or zid,
                "Ground Hours (OpenAQ)": gz.get("distinct_pm25_hours", 0),
                "Ground Rows": gz.get("hourly_pm25_rows", 0),
                "Ground Latest Obs": format_timestamp(gz.get("latest_pm25_utc"), tz_mode=tz_mode),
                "Model Hours (Open-Meteo)": mz.get("distinct_pm25_hours", 0),
                "Model Rows": mz.get("hourly_pm25_rows", 0),
                "Model Latest Obs": format_timestamp(mz.get("latest_pm25_utc"), tz_mode=tz_mode),
            }
        )
    st.markdown("**Zone-Level Gold Coverage Table**")
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    if zones_res.ok and zones_res.data:
        with st.expander("Configured Bengaluru Zone Coordinates (Approximate Reference Centroids)"):
            st.caption(zones_res.data.get("coordinate_note", ""))
            st.dataframe(pd.DataFrame(zones_res.data.get("zones") or []), use_container_width=True, hide_index=True)
