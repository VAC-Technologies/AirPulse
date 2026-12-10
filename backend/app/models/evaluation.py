"""Time-series forecasting evaluation metrics and dataset sufficiency checks."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    *,
    min_r2_samples: int = 30,
) -> dict[str, Any]:
    """Compute MAE, RMSE, and statistically meaningful R^2 for a prediction slice."""
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_pred_arr = np.asarray(y_pred, dtype=np.float64)
    sample_count = int(len(y_true_arr))
    if sample_count == 0 or sample_count != len(y_pred_arr):
        raise ValueError("y_true and y_pred must be non-empty arrays of identical length.")

    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    rmse = float(root_mean_squared_error(y_true_arr, y_pred_arr))

    r2_value: float | None = None
    r2_omitted_reason: str | None = None
    if sample_count < min_r2_samples:
        r2_omitted_reason = (
            f"Sample count ({sample_count}) is below minimum threshold ({min_r2_samples}) "
            "for statistically meaningful R^2."
        )
    elif float(np.var(y_true_arr)) <= 1e-12:
        r2_omitted_reason = "Target values have zero variance; R^2 is undefined."
    else:
        r2_value = float(r2_score(y_true_arr, y_pred_arr))

    return {
        "sample_count": sample_count,
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2_value, 4) if r2_value is not None else None,
        "r2_omitted_reason": r2_omitted_reason,
    }


def compute_zone_metrics(
    df: pd.DataFrame,
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    *,
    min_r2_samples: int = 30,
) -> dict[str, dict[str, Any]]:
    """Compute per-zone MAE/RMSE/R^2 diagnostics for an evaluation split."""
    if "zone_id" not in df.columns or df.empty:
        return {}
    work = pd.DataFrame(
        {
            "zone_id": df["zone_id"].astype(str).to_numpy(),
            "y_true": np.asarray(y_true, dtype=np.float64),
            "y_pred": np.asarray(y_pred, dtype=np.float64),
        }
    )
    results: dict[str, dict[str, Any]] = {}
    for zone_id, grp in work.groupby("zone_id", sort=True):
        results[str(zone_id)] = compute_regression_metrics(
            grp["y_true"],
            grp["y_pred"],
            min_r2_samples=min_r2_samples,
        )
    return results


def assess_dataset_sufficiency(
    *,
    distinct_hours: int,
    train_rows: int,
    val_rows: int,
    test_rows: int,
    min_sufficient_hours: int = 72,
    min_partition_rows: int = 15,
    min_r2_samples: int = 30,
) -> tuple[bool, list[str]]:
    """Evaluate whether historical data volume supports reliable real-world metrics."""
    warnings: list[str] = []
    if distinct_hours < min_sufficient_hours:
        warnings.append(
            f"Distinct observed hours ({distinct_hours}) < minimum sufficient history "
            f"({min_sufficient_hours}h / {min_sufficient_hours / 24.0:.1f} days)."
        )
    if train_rows < min_partition_rows:
        warnings.append(
            f"Training rows ({train_rows}) < minimum recommended rows ({min_partition_rows})."
        )
    if val_rows < min_partition_rows:
        warnings.append(
            f"Validation rows ({val_rows}) < minimum recommended rows ({min_partition_rows})."
        )
    if test_rows < min_partition_rows:
        warnings.append(
            f"Test rows ({test_rows}) < minimum recommended rows ({min_partition_rows})."
        )
    if test_rows < min_r2_samples:
        warnings.append(
            f"Test sample count ({test_rows}) < minimum required ({min_r2_samples}) "
            "for statistically meaningful R^2."
        )
    return (len(warnings) == 0), warnings
