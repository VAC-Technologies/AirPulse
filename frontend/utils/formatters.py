"""Formatting helpers ensuring missing values and timestamps are never misrepresented."""

from datetime import datetime, timezone
from math import isfinite
from typing import Any

from zoneinfo import ZoneInfo

_IST = ZoneInfo("Asia/Kolkata")


def format_metric_value(
    value: Any,
    *,
    unit: str = "",
    decimals: int = 1,
    missing_label: str = "Not available",
) -> str:
    """Format a numeric value with unit; never substitutes 0 for missing data."""
    if value is None or isinstance(value, bool):
        return missing_label
    try:
        num = float(value)
    except (TypeError, ValueError):
        return missing_label
    if not isfinite(num):
        return missing_label
    rendered = f"{num:.{decimals}f}"
    return f"{rendered} {unit}".strip() if unit else rendered


def format_timestamp(
    raw_ts: Any,
    *,
    tz_mode: str = "IST",
    missing_label: str = "Not yet collected",
) -> str:
    """Format an ISO-8601 UTC timestamp cleanly without confusing observation and poll times."""
    if raw_ts is None:
        return missing_label
    text = str(raw_ts).strip()
    if not text:
        return missing_label
    normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return text
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    if tz_mode.upper() == "IST":
        local_dt = dt.astimezone(_IST)
        return local_dt.strftime("%Y-%m-%d %H:%M IST")
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def source_display_name(source_type: str | None) -> str:
    """Return clear user-facing label distinguishing ground vs model sources."""
    if source_type == "ground_observation":
        return "Ground Observations (OpenAQ)"
    if source_type == "model_forecast":
        return "Model Forecast (Open-Meteo AQ)"
    return str(source_type or "Unknown source")
