"""Design tokens and Plotly dark styling aligned with docs/ui-reference.png."""

from typing import Any

import plotly.graph_objects as go

PALETTE: dict[str, str] = {
    "bg_canvas": "#0D0F10",
    "bg_sidebar": "#17191B",
    "bg_card": "#16181A",
    "bg_subcard": "#1E2023",
    "bg_badge": "#26292E",
    "border_subtle": "#26292E",
    "border_strong": "#32363D",
    "text_primary": "#F3F4F6",
    "text_secondary": "#A1A7B3",
    "text_muted": "#737984",
    "status_healthy": "#34D399",
    "status_warning": "#F59E0B",
    "status_critical": "#EF4444",
    "status_unavailable": "#6B7280",
    "accent_ground": "#38BDF8",
    "accent_model": "#A78BFA",
    "accent_weather": "#FBBF24",
    "bar_fill": "#4B5563",
}

STATUS_BADGE_MAP: dict[str, tuple[str, str]] = {
    "healthy": ("Healthy", "#34D399"),
    "sufficient": ("Sufficient", "#34D399"),
    "no_drift": ("No Drift", "#34D399"),
    "completed": ("Validated", "#34D399"),
    "validated_production": ("Validated Production", "#34D399"),
    "validated_baseline_available": ("Validated Baseline", "#34D399"),
    "warning": ("Warning", "#F59E0B"),
    "moderate_drift": ("Moderate Drift", "#F59E0B"),
    "early_pilot": ("Early Pilot", "#F59E0B"),
    "pilot_quality_validation_warnings": ("Early Pilot Warnings", "#F59E0B"),
    "unvalidated_artifact": ("Unvalidated", "#F59E0B"),
    "unvalidated_artifacts": ("Unvalidated", "#F59E0B"),
    "critical": ("Critical", "#EF4444"),
    "significant_drift": ("Significant Drift", "#EF4444"),
    "significant_shift": ("Significant Shift", "#EF4444"),
    "failed_quality_gate": ("Failed Quality Gate", "#EF4444"),
    "unhealthy": ("Unhealthy", "#EF4444"),
    "unavailable": ("Unavailable", "#EF4444"),
    "degraded": ("Degraded", "#F59E0B"),
    "benchmark_only": ("Benchmark Only", "#6B7280"),
    "insufficient_data": ("Insufficient Data", "#6B7280"),
    "insufficient_ground_truth_history": ("Insufficient Ground Truth", "#6B7280"),
    "undetermined_insufficient_ground_truth": ("Undetermined (<72h)", "#6B7280"),
    "no_artifacts": ("No Artifacts", "#6B7280"),
    "no_predictions": ("No Predictions", "#6B7280"),
    "empty": ("Not Yet Collected", "#6B7280"),
    "missing": ("Missing", "#6B7280"),
}


def status_label_and_color(raw_status: str | None) -> tuple[str, str]:
    """Return consistent UI label and hex color for any backend status string."""
    key = str(raw_status or "").strip().lower()
    if key in STATUS_BADGE_MAP:
        return STATUS_BADGE_MAP[key]
    return (key.replace("_", " ").title() or "Unknown", PALETTE["status_unavailable"])


def apply_dark_plotly_layout(
    fig: go.Figure,
    *,
    height: int = 280,
    margin: dict[str, int] | None = None,
    show_legend: bool = False,
) -> go.Figure:
    """Apply consistent matte charcoal styling to all AirPulse Plotly visualizations."""
    resolved_margin = margin or {"l": 14, "r": 14, "t": 14, "b": 18}
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={
            "family": "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
            "color": PALETTE["text_secondary"],
            "size": 12,
        },
        height=height,
        margin=resolved_margin,
        showlegend=show_legend,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11, "color": PALETTE["text_secondary"]},
        },
        hoverlabel={
            "bgcolor": "#1F2328",
            "bordercolor": PALETTE["border_strong"],
            "font": {"color": PALETTE["text_primary"], "size": 12},
        },
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(255,255,255,0.05)",
        zeroline=False,
        linecolor="rgba(255,255,255,0.08)",
        tickfont={"color": PALETTE["text_muted"], "size": 11},
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(255,255,255,0.05)",
        zeroline=False,
        linecolor="rgba(255,255,255,0.08)",
        tickfont={"color": PALETTE["text_muted"], "size": 11},
    )
    return fig
