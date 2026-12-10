"""Frontend validation helpers enforcing strict AirPulse data integrity invariants."""

from collections.abc import Sequence
from typing import Any

import pandas as pd

ALLOWED_SOURCE_TYPES: tuple[str, ...] = ("ground_observation", "model_forecast")


class SourceMixingError(ValueError):
    """Raised if frontend processing encounters mixed ground and model observations."""


def validate_source_type(source_type: str) -> str:
    """Validate and return an explicit AirPulse source classification."""
    cleaned = str(source_type or "").strip()
    if cleaned not in ALLOWED_SOURCE_TYPES:
        raise ValueError(
            f"Unsupported source_type={source_type!r}. Must be one of {ALLOWED_SOURCE_TYPES}."
        )
    return cleaned


def assert_isolated_source_records(
    records: Sequence[dict[str, Any]],
    *,
    expected_source_type: str,
) -> list[dict[str, Any]]:
    """Verify a record collection strictly belongs to `expected_source_type` without mixing."""
    validated = validate_source_type(expected_source_type)
    isolated: list[dict[str, Any]] = []
    for rec in records:
        rec_st = str(rec.get("source_type") or "").strip()
        if rec_st and rec_st != validated:
            raise SourceMixingError(
                f"Detected mixed source_type={rec_st!r} inside {validated!r} view."
            )
        isolated.append(rec)
    return isolated


def records_to_parameter_frame(
    records: Sequence[dict[str, Any]],
    *,
    parameter: str,
    expected_source_type: str | None = None,
) -> pd.DataFrame:
    """Convert hourly API points for one parameter into a chronological DataFrame cleanly."""
    if not records:
        return pd.DataFrame(
            columns=["zone_id", "zone_name", "hour_utc", "avg_value", "unit", "source", "source_type"]
        )
    scoped = (
        assert_isolated_source_records(records, expected_source_type=expected_source_type)
        if expected_source_type is not None
        else list(records)
    )
    filtered = [r for r in scoped if r.get("parameter") == parameter]
    if not filtered:
        return pd.DataFrame(
            columns=["zone_id", "zone_name", "hour_utc", "avg_value", "unit", "source", "source_type"]
        )
    df = pd.DataFrame(filtered)
    df["hour_utc"] = pd.to_datetime(df["hour_utc"], utc=True, errors="coerce")
    df["avg_value"] = pd.to_numeric(df["avg_value"], errors="coerce")
    df = df.dropna(subset=["hour_utc"]).sort_values(["zone_id", "hour_utc"]).reset_index(drop=True)
    return df
