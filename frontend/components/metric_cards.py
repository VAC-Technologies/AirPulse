"""Reusable KPI, hero snapshot, environmental tile, and diagnostic card components."""

from html import escape
from typing import Any

import streamlit as st

from frontend.components.status import status_pill_html
from frontend.styles.theme import PALETTE
from frontend.utils.formatters import format_metric_value, format_timestamp, source_display_name
from frontend.utils.html import clean_html, render_html


def render_hero_pm25_card(
    *,
    kpis: dict[str, Any],
    sufficiency_status: str | None,
    observed_hours: int | None,
    required_hours: int | None,
    tz_mode: str = "IST",
) -> None:
    """Render top-right hero PM2.5 snapshot card matching reference right hero box."""
    source_type = kpis["source_type"]
    mean_pm25 = kpis.get("bengaluru_zone_mean_pm2_5")
    latest_point = kpis.get("latest_pm2_5")
    covered = kpis.get("covered_zones_count")
    total_zones = kpis.get("total_zones", 10)

    hero_val = format_metric_value(mean_pm25, unit="", decimals=1, missing_label="N/A")
    hero_unit = (
        f"{latest_point['unit']} across covered zones"
        if mean_pm25 is not None and latest_point
        else "No PM2.5 readings collected"
    )
    obs_ts = format_timestamp(
        kpis.get("latest_observation_utc"),
        tz_mode=tz_mode,
        missing_label="Not yet collected",
    )
    src_label = latest_point.get("source") if latest_point else source_display_name(source_type)

    pill = status_pill_html(sufficiency_status or "insufficient_data")
    hours_note = (
        f"{observed_hours}h / {required_hours}h history"
        if observed_hours is not None and required_hours is not None
        else "History not evaluated"
    )
    zone_cov_str = (
        f"{covered} / {total_zones} zones reporting"
        if covered is not None
        else "Coverage unavailable"
    )

    render_html(
        f"""
        <div class="ap-hero-panel">
          <div>
            <div class="ap-card-header" style="margin-bottom:6px;">
              <span class="ap-card-title" style="letter-spacing:0.03em; font-size:0.85rem;">
                LATEST PM2.5 CONCENTRATION
              </span>
              {pill}
            </div>
            <div style="display:flex; justify-content:space-between; color:{PALETTE["text_muted"]}; font-size:0.78rem;">
              <span>{escape(str(src_label))}</span>
              <span>Bengaluru</span>
            </div>
          </div>

          <div style="display:flex; align-items:center; justify-content:space-between;
                      padding:14px 0; border-top:1px solid {PALETTE["border_subtle"]};
                      border-bottom:1px solid {PALETTE["border_subtle"]}; margin:10px 0;">
            <div>
              <div class="ap-hero-number">{escape(hero_val)}</div>
              <div style="font-size:0.8rem; color:{PALETTE["text_secondary"]}; margin-top:4px;">
                {escape(hero_unit)}
              </div>
            </div>
            <div style="text-align:right;">
              <div style="font-size:0.82rem; font-weight:600; color:{PALETTE["text_primary"]};">
                {escape(zone_cov_str)}
              </div>
              <div style="font-size:0.75rem; color:{PALETTE["text_muted"]}; margin-top:4px;">
                {escape(hours_note)}
              </div>
            </div>
          </div>

          <div style="font-size:0.76rem; color:{PALETTE["text_muted"]}; line-height:1.4;">
            <div><strong style="color:{PALETTE["text_secondary"]};">Latest Observation:</strong> {escape(obs_ts)}</div>
            <div style="margin-top:3px;">Direct PM2.5 metric (not converted to official CPCB AQI).</div>
          </div>
        </div>
        """
    )


def render_environmental_subtiles(
    *,
    kpis: dict[str, Any],
    tz_mode: str = "IST",
) -> None:
    """Render the 4-tile Environmental Data card matching row 2 left of reference."""
    pm25_pt = kpis.get("latest_pm2_5")
    pm10_pt = kpis.get("latest_pm10")
    temp_pt = kpis.get("latest_temperature")
    hum_pt = kpis.get("latest_humidity")
    covered = kpis.get("covered_zones_count")
    total_zones = kpis.get("total_zones", 10)

    tiles = [
        {
            "icon": "◔",
            "value": format_metric_value(
                pm25_pt["avg_value"] if pm25_pt else None,
                unit=pm25_pt.get("unit", "ug/m3") if pm25_pt else "",
                decimals=1,
            ),
            "label": "Latest PM2.5",
            "src": (
                f"{pm25_pt['source']} · {pm25_pt['zone_name']}"
                if pm25_pt
                else "No ground/model point"
            ),
            "ts": format_timestamp(pm25_pt["hour_utc"], tz_mode=tz_mode) if pm25_pt else "Not available",
        },
        {
            "icon": "≋",
            "value": format_metric_value(
                pm10_pt["avg_value"] if pm10_pt else None,
                unit=pm10_pt.get("unit", "ug/m3") if pm10_pt else "",
                decimals=1,
            ),
            "label": "Latest PM10",
            "src": (
                f"{pm10_pt['source']} · {pm10_pt['zone_name']}"
                if pm10_pt
                else "Unavailable in slice"
            ),
            "ts": format_timestamp(pm10_pt["hour_utc"], tz_mode=tz_mode) if pm10_pt else "Not available",
        },
        {
            "icon": "🌡",
            "value": format_metric_value(
                temp_pt["avg_value"] if temp_pt else None,
                unit="°C",
                decimals=1,
            ),
            "label": "Temperature",
            "src": f"{temp_pt['source']} (weather)" if temp_pt else "Weather unavailable",
            "ts": format_timestamp(temp_pt["hour_utc"], tz_mode=tz_mode) if temp_pt else "Not available",
        },
        {
            "icon": "💧",
            "value": (
                f"{format_metric_value(hum_pt['avg_value'], unit='%', decimals=0)} · {covered}/{total_zones}z"
                if hum_pt and covered is not None
                else format_metric_value(hum_pt["avg_value"] if hum_pt else None, unit="%", decimals=0)
            ),
            "label": "Humidity · Zones",
            "src": f"{hum_pt['source']} · Active Zones" if hum_pt else "Unavailable",
            "ts": format_timestamp(hum_pt["hour_utc"], tz_mode=tz_mode) if hum_pt else "Not available",
        },
    ]

    tile_html_parts = []
    for item in tiles:
        tile_html_parts.append(
            clean_html(
                f"""
                <div class="ap-subtile">
                  <div class="ap-icon-circle">{escape(item["icon"])}</div>
                  <div class="ap-subtile-val">{escape(item["value"])}</div>
                  <div class="ap-subtile-label">{escape(item["label"])}</div>
                  <div class="ap-subtile-src">{escape(item["src"])}</div>
                  <div class="ap-subtile-src">{escape(item["ts"])}</div>
                </div>
                """
            )
        )

    render_html(
        f"""
        <div class="ap-card" style="height:100%;">
          <div class="ap-card-header">
            <span class="ap-card-title">Environmental Observations</span>
            <span class="ap-card-meta">Observed & Weather Provenance Separated</span>
          </div>
          <div class="ap-subtile-grid">
            {"".join(tile_html_parts)}
          </div>
        </div>
        """
    )


def render_diagnostic_summary_card(
    *,
    title: str,
    rows: list[tuple[str, str, str, str]],
) -> None:
    """Render compact 3-row icon-badged diagnostics card matching reference right card.

    Each tuple in `rows`: `(icon, label, detail_text, status_key)`.
    """
    rendered_rows: list[str] = []
    for icon, label, detail_text, status_key in rows:
        pill = status_pill_html(status_key)
        rendered_rows.append(
            clean_html(
                f"""
                <div class="ap-diag-row">
                  <div class="ap-icon-circle" style="width:28px; height:28px; flex-shrink:0; font-size:0.8rem;">
                    {escape(icon)}
                  </div>
                  <div style="flex:1; min-width:0;">
                    <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
                      <span style="font-size:0.82rem; font-weight:600; color:{PALETTE["text_primary"]};">
                        {escape(label)}
                      </span>
                      {pill}
                    </div>
                    <div style="font-size:0.75rem; color:{PALETTE["text_secondary"]}; margin-top:3px;">
                      {escape(detail_text)}
                    </div>
                  </div>
                </div>
                """
            )
        )

    render_html(
        f"""
        <div class="ap-card" style="height:100%;">
          <div class="ap-card-header">
            <span class="ap-card-title">{escape(title)}</span>
            <span class="ap-card-meta">Live API Checks</span>
          </div>
          {"".join(rendered_rows)}
        </div>
        """
    )
