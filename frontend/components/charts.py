"""Dark-themed Plotly visualizations aligned with docs/ui-reference.png."""

from typing import Any

import pandas as pd
import plotly.graph_objects as go

from frontend.styles.theme import PALETTE, apply_dark_plotly_layout
from frontend.utils.formatters import format_timestamp


def build_bengaluru_zone_map(
    map_df: pd.DataFrame,
    *,
    source_type: str,
    tz_mode: str = "IST",
) -> go.Figure:
    """Render dark-canvas Bengaluru zone centroid map cleanly with Carto DarkMatter tiles."""
    fig = go.Figure()
    if map_df.empty:
        return apply_dark_plotly_layout(fig, height=295)

    colors: list[str] = []
    labels: list[str] = []
    hover_texts: list[str] = []

    for _, row in map_df.iterrows():
        pm25 = row.get("latest_pm2_5")
        has_data = bool(row.get("has_data"))
        if pm25 is None or pd.isna(pm25) or not has_data:
            colors.append(PALETTE["status_unavailable"])
            labels.append(f"{row['zone_name']} (No data)")
            pm_line = "PM2.5: Not available"
        else:
            val = float(pm25)
            if val <= 30.0:
                colors.append("#22C55E")
            elif val <= 60.0:
                colors.append("#F59E0B")
            else:
                colors.append("#EF4444")
            labels.append(f"{int(round(val))}")
            pm_line = f"PM2.5: {val:.1f} {row.get('unit', 'ug/m3')}"

        obs_str = format_timestamp(
            row.get("latest_hour_utc"),
            tz_mode=tz_mode,
            missing_label="Not yet collected",
        )
        hover_texts.append(
            f"<b>{row['zone_name']}</b><br>"
            f"{pm_line}<br>"
            f"Hours observed: {int(row.get('distinct_hours', 0))}<br>"
            f"Latest obs: {obs_str}<br>"
            f"Source: {row.get('aq_source') or source_type}<br>"
            f"<i>Approx. zone centroid ({row['latitude']:.4f}, {row['longitude']:.4f})</i>"
        )

    fig.add_trace(
        go.Scattermap(
            lat=map_df["latitude"],
            lon=map_df["longitude"],
            mode="markers+text",
            marker={
                "size": 20,
                "color": colors,
                "opacity": 0.92,
            },
            text=labels,
            textposition="top center",
            textfont={"size": 10, "color": "#E5E7EB"},
            hovertext=hover_texts,
            hoverinfo="text",
        )
    )

    fig.update_layout(
        map={
            "style": "carto-darkmatter",
            "center": {"lat": 12.9716, "lon": 77.6100},
            "zoom": 10.1,
        },
        paper_bgcolor="rgba(0,0,0,0)",
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        height=295,
        hoverlabel={
            "bgcolor": "#1F2328",
            "bordercolor": PALETTE["border_strong"],
            "font": {"color": PALETTE["text_primary"], "size": 12},
        },
    )
    return fig


def build_pm25_trend_chart(
    trend_df: pd.DataFrame,
    *,
    source_type: str,
    tz_mode: str = "IST",
    height: int = 230,
) -> go.Figure:
    """Render sleek dark area trend chart matching reference 'Index of The Day' panel."""
    fig = go.Figure()
    if trend_df.empty:
        fig.add_annotation(
            text="No chronological PM2.5 observations available",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font={"color": PALETTE["text_muted"], "size": 12},
        )
        return apply_dark_plotly_layout(fig, height=height)

    ts_col = trend_df["hour_utc"]
    if tz_mode.upper() == "IST":
        x_vals = ts_col.dt.tz_convert("Asia/Kolkata")
    else:
        x_vals = ts_col.dt.tz_convert("UTC")

    line_color = (
        PALETTE["accent_ground"]
        if source_type == "ground_observation"
        else PALETTE["accent_model"]
    )
    fill_color = (
        "rgba(56, 189, 248, 0.16)"
        if source_type == "ground_observation"
        else "rgba(167, 139, 250, 0.16)"
    )

    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=trend_df["avg_value"],
            mode="lines",
            line={"color": line_color, "width": 2.4, "shape": "spline"},
            fill="tozeroy",
            fillcolor=fill_color,
            hovertemplate="%{x|%d %b %H:%M}<br>PM2.5: %{y:.2f} ug/m3<extra></extra>",
        )
    )
    # Highlight latest point like reference circular dot
    fig.add_trace(
        go.Scatter(
            x=[x_vals.iloc[-1]],
            y=[trend_df["avg_value"].iloc[-1]],
            mode="markers",
            marker={
                "size": 9,
                "color": "#0D0F10",
                "line": {"color": "#F3F4F6", "width": 2.2},
            },
            hoverinfo="skip",
        )
    )

    apply_dark_plotly_layout(fig, height=height, margin={"l": 36, "r": 12, "t": 10, "b": 28})
    fig.update_yaxes(title_text="µg/m³", title_font={"size": 11, "color": PALETTE["text_muted"]})
    return fig


def build_pm25_heatmap(
    matrix_df: pd.DataFrame,
    *,
    height: int = 270,
) -> go.Figure:
    """Render dark-slate hourly matrix heatmap inspired by the reference Forecast grid."""
    fig = go.Figure()
    if matrix_df.empty:
        fig.add_annotation(
            text="Insufficient hourly observations for zone-by-hour matrix",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font={"color": PALETTE["text_muted"], "size": 12},
        )
        return apply_dark_plotly_layout(fig, height=height)

    fig.add_trace(
        go.Heatmap(
            z=matrix_df.to_numpy(),
            x=list(matrix_df.columns),
            y=list(matrix_df.index),
            colorscale=[
                [0.0, "#23272D"],
                [0.35, "#3E4752"],
                [0.65, "#8C98A4"],
                [0.85, "#D97706"],
                [1.0, "#EF4444"],
            ],
            xgap=3,
            ygap=3,
            hoverongaps=False,
            hovertemplate="Zone: %{y}<br>Time: %{x}<br>PM2.5: %{z:.1f} ug/m3<extra></extra>",
            colorbar={
                "thickness": 10,
                "tickfont": {"color": PALETTE["text_muted"], "size": 10},
                "title": {"text": "µg/m³", "font": {"color": PALETTE["text_muted"], "size": 10}},
            },
        )
    )
    apply_dark_plotly_layout(fig, height=height, margin={"l": 115, "r": 14, "t": 10, "b": 42})
    fig.update_xaxes(showgrid=False, tickangle=-35)
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return fig


def build_drift_psi_bar_chart(
    feature_reports: dict[str, dict[str, Any]],
    *,
    psi_warning: float,
    psi_critical: float,
    height: int = 280,
) -> go.Figure:
    """Plot PSI per feature with configurable warning/critical threshold lines."""
    fig = go.Figure()
    items = [
        (name, info["psi"], info.get("status"))
        for name, info in sorted(feature_reports.items())
        if info.get("psi") is not None
    ]
    if not items:
        fig.add_annotation(
            text="Drift PSI unavailable (insufficient reference/current samples or zero variance)",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font={"color": PALETTE["text_muted"], "size": 12},
        )
        return apply_dark_plotly_layout(fig, height=height)

    names = [x[0] for x in items]
    psis = [float(x[1]) for x in items]
    bar_colors = [
        PALETTE["status_critical"]
        if val >= psi_critical
        else (PALETTE["status_warning"] if val >= psi_warning else PALETTE["status_healthy"])
        for val in psis
    ]

    fig.add_trace(
        go.Bar(
            x=names,
            y=psis,
            marker_color=bar_colors,
            hovertemplate="%{x}<br>PSI: %{y:.4f}<extra></extra>",
        )
    )
    fig.add_hline(
        y=psi_warning,
        line_dash="dot",
        line_color=PALETTE["status_warning"],
        annotation_text=f"Warning ({psi_warning})",
        annotation_font_color=PALETTE["status_warning"],
    )
    fig.add_hline(
        y=psi_critical,
        line_dash="dash",
        line_color=PALETTE["status_critical"],
        annotation_text=f"Critical ({psi_critical})",
        annotation_font_color=PALETTE["status_critical"],
    )
    apply_dark_plotly_layout(fig, height=height, margin={"l": 40, "r": 16, "t": 20, "b": 68})
    fig.update_xaxes(tickangle=-35)
    fig.update_yaxes(title_text="PSI", title_font={"size": 11, "color": PALETTE["text_muted"]})
    return fig


def build_coverage_comparison_chart(
    coverage_payload: dict[str, Any],
    *,
    height: int = 300,
) -> go.Figure:
    """Compare distinct observed PM2.5 hours per zone strictly keeping sources separate."""
    fig = go.Figure()
    sources = coverage_payload.get("sources") or {}
    g_by_zone = (sources.get("ground_observation") or {}).get("by_zone") or {}
    m_by_zone = (sources.get("model_forecast") or {}).get("by_zone") or {}
    all_zones = sorted(set(g_by_zone.keys()) | set(m_by_zone.keys()))
    if not all_zones:
        return apply_dark_plotly_layout(fig, height=height)

    zone_names = [
        (g_by_zone.get(z) or m_by_zone.get(z) or {}).get("zone_name", z)
        for z in all_zones
    ]
    g_hours = [int((g_by_zone.get(z) or {}).get("distinct_pm25_hours", 0)) for z in all_zones]
    m_hours = [int((m_by_zone.get(z) or {}).get("distinct_pm25_hours", 0)) for z in all_zones]

    fig.add_trace(
        go.Bar(
            name="Ground Observations (OpenAQ)",
            x=zone_names,
            y=g_hours,
            marker_color=PALETTE["accent_ground"],
        )
    )
    fig.add_trace(
        go.Bar(
            name="Model Forecast (Open-Meteo AQ)",
            x=zone_names,
            y=m_hours,
            marker_color=PALETTE["accent_model"],
        )
    )
    fig.update_layout(barmode="group")
    apply_dark_plotly_layout(
        fig,
        height=height,
        margin={"l": 40, "r": 14, "t": 34, "b": 60},
        show_legend=True,
    )
    fig.update_xaxes(tickangle=-30)
    fig.update_yaxes(title_text="Distinct Hours", title_font={"size": 11, "color": PALETTE["text_muted"]})
    return fig
