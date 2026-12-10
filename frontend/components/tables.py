"""Watchlist bar table and missing-safe tabular components."""

from html import escape

import pandas as pd
import streamlit as st

from frontend.styles.theme import PALETTE
from frontend.utils.formatters import format_metric_value, format_timestamp
from frontend.utils.html import clean_html, render_html


def render_zone_watchlist_card(
    map_df: pd.DataFrame,
    *,
    source_type: str,
    tz_mode: str = "IST",
) -> None:
    """Render sleek Watchlist bar table matching reference bottom-right panel."""
    if map_df.empty:
        render_html(
            f"""
            <div class="ap-card">
              <div class="ap-card-header">
                <span class="ap-card-title">Bengaluru Zone Watchlist</span>
                <span class="ap-card-meta">{escape(source_type)}</span>
              </div>
              <div style="color:{PALETTE["text_muted"]}; font-size:0.84rem;">
                Zone watchlist unavailable.
              </div>
            </div>
            """
        )
        return

    valid_vals = map_df["latest_pm2_5"].dropna()
    scale_max = max(120.0, float(valid_vals.max()) if not valid_vals.empty else 120.0)

    ordered = map_df.sort_values(
        by=["has_data", "latest_pm2_5", "distinct_hours", "zone_name"],
        ascending=[False, False, False, True],
        na_position="last",
    )

    row_html_list: list[str] = [
        clean_html(
            f"""
            <div class="ap-watchlist-row" style="color:{PALETTE["text_muted"]}; font-size:0.73rem;
                        font-weight:600; text-transform:uppercase; border-bottom:1px solid {PALETTE["border_strong"]};">
              <span>Zone</span>
              <span>Latest PM2.5 Level</span>
              <span>Hours</span>
              <span style="text-align:right;">Latest Obs</span>
            </div>
            """
        )
    ]

    for _, row in ordered.iterrows():
        pm25 = row.get("latest_pm2_5")
        hours = int(row.get("distinct_hours", 0))
        obs_str = format_timestamp(
            row.get("latest_hour_utc"),
            tz_mode=tz_mode,
            missing_label="Not yet collected",
        )
        # Keep watchlist compact by showing time portion when recent
        short_obs = obs_str.replace(" IST", "").replace(" UTC", "")
        if pm25 is None or pd.isna(pm25):
            bar_pct = 0.0
            bar_color = PALETTE["status_unavailable"]
            val_label = "Not available"
        else:
            val = float(pm25)
            bar_pct = max(6.0, min(100.0, (val / scale_max) * 100.0))
            bar_color = (
                PALETTE["status_healthy"]
                if val <= 30.0
                else (PALETTE["status_warning"] if val <= 60.0 else PALETTE["status_critical"])
            )
            val_label = format_metric_value(val, unit=str(row.get("unit") or "ug/m3"), decimals=1)

        row_html_list.append(
            clean_html(
                f"""
                <div class="ap-watchlist-row">
                  <span style="font-weight:500; color:{PALETTE["text_primary"]};">
                    {escape(str(row["zone_name"]))}
                  </span>
                  <div>
                    <div style="display:flex; justify-content:space-between; font-size:0.75rem;
                                color:{PALETTE["text_secondary"]}; margin-bottom:4px;">
                      <span>{escape(val_label)}</span>
                    </div>
                    <div class="ap-bar-track">
                      <div class="ap-bar-fill" style="width:{bar_pct:.1f}%; background-color:{bar_color};"></div>
                    </div>
                  </div>
                  <span style="color:{PALETTE["text_secondary"]}; font-variant-numeric:tabular-nums;">
                    {hours}h
                  </span>
                  <span style="text-align:right; color:{PALETTE["text_muted"]}; font-size:0.74rem;
                               font-variant-numeric:tabular-nums;">
                    {escape(short_obs)}
                  </span>
                </div>
                """
            )
        )

    render_html(
        f"""
        <div class="ap-card">
          <div class="ap-card-header">
            <span class="ap-card-title">Bengaluru Zone Watchlist</span>
            <span class="ap-card-meta">10 Configured Zones · {escape(source_type)}</span>
          </div>
          {"".join(row_html_list)}
        </div>
        """
    )
