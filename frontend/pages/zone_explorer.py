"""Page 2: Zone Explorer for inspecting each Bengaluru zone with strict source separation."""

from html import escape
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.components.charts import build_pm25_trend_chart
from frontend.components.status import render_empty_or_unavailable_card
from frontend.services.api_client import AirPulseAPIClient
from frontend.services.dashboard_service import build_hourly_pm25_trend
from frontend.styles.theme import PALETTE, apply_dark_plotly_layout
from frontend.utils.data_validation import records_to_parameter_frame
from frontend.utils.formatters import format_metric_value, format_timestamp
from frontend.utils.html import render_card_header, render_html


def _render_weather_chart(
    weather_records: list[dict[str, Any]],
    *,
    tz_mode: str,
) -> go.Figure:
    fig = go.Figure()
    if not weather_records:
        fig.add_annotation(
            text="No Gold meteorological measurements available for this zone",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font={"color": PALETTE["text_muted"], "size": 12},
        )
        return apply_dark_plotly_layout(fig, height=250)

    df = pd.DataFrame(weather_records)
    df["hour_utc"] = pd.to_datetime(df["hour_utc"], utc=True, errors="coerce")
    df = df.dropna(subset=["hour_utc"]).sort_values("hour_utc")
    tz_target = "Asia/Kolkata" if tz_mode.upper() == "IST" else "UTC"

    specs = [
        ("temperature_2m", "Temp (°C)", "#FBBF24"),
        ("relative_humidity_2m", "Humidity (%)", "#38BDF8"),
        ("wind_speed_10m", "Wind (m/s or km/h)", "#34D399"),
    ]
    for param, label, color in specs:
        sub = df[df["parameter"] == param]
        if sub.empty:
            continue
        x_vals = sub["hour_utc"].dt.tz_convert(tz_target)
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=sub["avg_value"],
                mode="lines",
                name=label,
                line={"color": color, "width": 2.0},
            )
        )

    apply_dark_plotly_layout(fig, height=250, margin={"l": 36, "r": 14, "t": 34, "b": 28}, show_legend=True)
    return fig


def render_zone_explorer_page(
    *,
    client: AirPulseAPIClient,
    tz_mode: str,
) -> None:
    """Allow detailed inspection of a Bengaluru zone keeping ground & model data separate."""
    zones_res = client.get_zones()
    if not zones_res.ok or not zones_res.data:
        render_empty_or_unavailable_card(
            title="Zone List Unavailable",
            reason=zones_res.error_message or "Unable to fetch configured zones from backend.",
            status_tag="unavailable",
        )
        return

    zones = zones_res.data.get("zones") or []
    zone_map = {z["zone_id"]: z for z in zones}
    zone_ids = [z["zone_id"] for z in zones]

    col_sel, col_hrs = st.columns([2.0, 1.0])
    with col_sel:
        selected_zone = st.selectbox(
            "Select Bengaluru Neighbourhood Zone",
            options=zone_ids,
            format_func=lambda zid: f"{zone_map[zid]['name']} ({zid})",
        )
    with col_hrs:
        hours_window = st.slider("History Window (Hours)", min_value=12, max_value=168, value=72, step=12)

    obs_res = client.get_data_observations(zone_id=selected_zone, limit_hours=hours_window)
    if not obs_res.ok or not obs_res.data:
        render_empty_or_unavailable_card(
            title="Zone Observations Unavailable",
            reason=obs_res.error_message or "Unable to retrieve Gold observations.",
            status_tag="unavailable",
        )
        return

    payload = obs_res.data
    zone_meta = zone_map[selected_zone]
    sources = payload.get("sources") or {}
    g_latest = ((sources.get("ground_observation") or {}).get("latest_by_zone") or {}).get(selected_zone) or {}
    m_latest = ((sources.get("model_forecast") or {}).get("latest_by_zone") or {}).get(selected_zone) or {}
    w_latest = (payload.get("weather_latest_by_zone") or {}).get(selected_zone) or {}

    render_html(
        f"""
        <div class="ap-card">
          <div class="ap-card-header">
            <span class="ap-card-title">{escape(zone_meta['name'])} — Zone Context</span>
            <span class="ap-card-meta">
              Approx. Centroid: {zone_meta['latitude']:.4f}, {zone_meta['longitude']:.4f} · {zone_meta['timezone']}
            </span>
          </div>
          <div style="font-size:0.82rem; color:{PALETTE["text_secondary"]};">
            Ground observations (OpenAQ) and modelled air quality (Open-Meteo AQ) are displayed
            separately below so atmospheric model values are never confused with physical station readings.
          </div>
        </div>
        """
    )

    # Latest Ground vs Model vs Weather comparison cards
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        g_pm25 = g_latest.get("pm2_5")
        g_pm10 = g_latest.get("pm10")
        render_html(
            f"""
            <div class="ap-card">
              <div class="ap-card-header">
                <span class="ap-card-title">Ground Observations (OpenAQ)</span>
                <span class="ap-card-meta" style="color:{PALETTE["accent_ground"]};">ground_observation</span>
              </div>
              <div style="font-size:1.35rem; font-weight:700; color:{PALETTE["text_primary"]};">
                {escape(format_metric_value(g_pm25['avg_value'] if g_pm25 else None, unit=g_pm25['unit'] if g_pm25 else '', decimals=1))}
              </div>
              <div style="font-size:0.78rem; color:{PALETTE["text_secondary"]}; margin-top:4px;">
                PM2.5 · {escape(format_timestamp(g_pm25['hour_utc'] if g_pm25 else None, tz_mode=tz_mode))}
              </div>
              <div style="font-size:0.8rem; color:{PALETTE["text_muted"]}; margin-top:8px;">
                PM10: {escape(format_metric_value(g_pm10['avg_value'] if g_pm10 else None, unit=g_pm10['unit'] if g_pm10 else '', decimals=1))}
              </div>
            </div>
            """
        )

    with c2:
        m_pm25 = m_latest.get("pm2_5")
        m_pm10 = m_latest.get("pm10")
        render_html(
            f"""
            <div class="ap-card">
              <div class="ap-card-header">
                <span class="ap-card-title">Modelled AQ (Open-Meteo AQ)</span>
                <span class="ap-card-meta" style="color:{PALETTE["accent_model"]};">model_forecast</span>
              </div>
              <div style="font-size:1.35rem; font-weight:700; color:{PALETTE["text_primary"]};">
                {escape(format_metric_value(m_pm25['avg_value'] if m_pm25 else None, unit=m_pm25['unit'] if m_pm25 else '', decimals=1))}
              </div>
              <div style="font-size:0.78rem; color:{PALETTE["text_secondary"]}; margin-top:4px;">
                PM2.5 · {escape(format_timestamp(m_pm25['hour_utc'] if m_pm25 else None, tz_mode=tz_mode))}
              </div>
              <div style="font-size:0.8rem; color:{PALETTE["text_muted"]}; margin-top:8px;">
                PM10: {escape(format_metric_value(m_pm10['avg_value'] if m_pm10 else None, unit=m_pm10['unit'] if m_pm10 else '', decimals=1))}
              </div>
            </div>
            """
        )

    with c3:
        t_pt = w_latest.get("temperature_2m")
        h_pt = w_latest.get("relative_humidity_2m")
        w_pt = w_latest.get("wind_speed_10m")
        render_html(
            f"""
            <div class="ap-card">
              <div class="ap-card-header">
                <span class="ap-card-title">Weather (Open-Meteo Weather)</span>
                <span class="ap-card-meta" style="color:{PALETTE["accent_weather"]};">model_forecast</span>
              </div>
              <div style="font-size:0.9rem; color:{PALETTE["text_primary"]}; line-height:1.65;">
                <div>Temp: <strong>{escape(format_metric_value(t_pt['avg_value'] if t_pt else None, unit='°C', decimals=1))}</strong></div>
                <div>Humidity: <strong>{escape(format_metric_value(h_pt['avg_value'] if h_pt else None, unit='%', decimals=0))}</strong></div>
                <div>Wind Speed: <strong>{escape(format_metric_value(w_pt['avg_value'] if w_pt else None, unit=w_pt['unit'] if w_pt else '', decimals=1))}</strong></div>
              </div>
              <div style="font-size:0.74rem; color:{PALETTE["text_muted"]}; margin-top:6px;">
                Obs: {escape(format_timestamp(t_pt['hour_utc'] if t_pt else None, tz_mode=tz_mode))}
              </div>
            </div>
            """
        )

    # Separate Ground vs Model trend charts
    ch1, ch2 = st.columns(2, gap="medium")
    with ch1:
        g_trend = build_hourly_pm25_trend(
            observations_payload=payload,
            source_type="ground_observation",
            zone_id=selected_zone,
        )
        with st.container(border=True):
            render_card_header(
                "Ground Station PM2.5 History",
                meta="OpenAQ · ground_observation",
            )
            if g_trend.empty:
                st.info(f"No OpenAQ ground PM2.5 measurements exist for {zone_meta['name']}.")
            else:
                st.plotly_chart(
                    build_pm25_trend_chart(
                        g_trend,
                        source_type="ground_observation",
                        tz_mode=tz_mode,
                        height=240,
                    ),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )

    with ch2:
        m_trend = build_hourly_pm25_trend(
            observations_payload=payload,
            source_type="model_forecast",
            zone_id=selected_zone,
        )
        with st.container(border=True):
            render_card_header(
                "Open-Meteo Model AQ PM2.5",
                meta="Open-Meteo · model_forecast",
            )
            if m_trend.empty:
                st.info(f"No Open-Meteo model PM2.5 points exist for {zone_meta['name']}.")
            else:
                st.plotly_chart(
                    build_pm25_trend_chart(
                        m_trend,
                        source_type="model_forecast",
                        tz_mode=tz_mode,
                        height=240,
                    ),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )

    # Weather chart + Ground vs Model PM10 table if present
    w_records = [
        r for r in (payload.get("weather_hourly_series") or []) if r.get("zone_id") == selected_zone
    ]
    with st.container(border=True):
        render_card_header(
            "Zone Microclimate Weather Series",
            meta="Open-Meteo Weather · model_forecast",
        )
        st.plotly_chart(
            _render_weather_chart(w_records, tz_mode=tz_mode),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    # PM10 table if any rows exist
    g_pm10_df = records_to_parameter_frame(
        (sources.get("ground_observation") or {}).get("hourly_series") or [],
        parameter="pm10",
        expected_source_type="ground_observation",
    )
    if not g_pm10_df.empty:
        with st.expander("Recent Ground PM10 Observations", expanded=False):
            disp = g_pm10_df.copy()
            disp["hour"] = disp["hour_utc"].dt.strftime("%Y-%m-%d %H:%M UTC")
            st.dataframe(
                disp[["zone_name", "hour", "avg_value", "unit", "source", "source_type"]],
                use_container_width=True,
                hide_index=True,
            )
