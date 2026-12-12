"""Time-series forecasting evaluation metrics and dataset sufficiency checks."""

from collections.abc import Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from backend.app.config.zones import ZONES_BY_ID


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


@dataclass(frozen=True)
class ModelQualityAssessment:
    """Governance quality gate outcome comparing an estimator against persistence."""

    quality_status: str  # validated_production | early_pilot | failed_quality_gate | benchmark_only | insufficient_data | invalid_metadata
    production_eligible: bool
    pilot_eligible: bool
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    zones_trained: list[str] = field(default_factory=list)
    uncovered_zones: list[str] = field(default_factory=list)


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        parsed = float(val)
    except (TypeError, ValueError):
        return None
    return parsed if np.isfinite(parsed) else None


def _extract_baseline_version(metadata: dict[str, Any]) -> str | None:
    """Return explicit persistence baseline version referenced in candidate metadata, if any."""
    for container in (metadata, metadata.get("evaluation_metrics") or {}):
        if not isinstance(container, dict):
            continue
        for key in (
            "baseline_model_version",
            "persistence_model_version",
            "persistence_version",
            "baseline_version",
        ):
            raw = container.get(key)
            if raw is not None and str(raw).strip():
                return str(raw).strip()
    return None


def _extract_eval_window(metadata: dict[str, Any]) -> dict[str, Any]:
    """Extract normalized time-range and split bounds for baseline alignment checks."""
    window: dict[str, Any] = {}
    dtr = metadata.get("data_time_range")
    if isinstance(dtr, dict) and (dtr.get("start_utc") or dtr.get("end_utc")):
        window["data_time_range"] = {
            "start_utc": dtr.get("start_utc"),
            "end_utc": dtr.get("end_utc"),
        }
    splits = metadata.get("split_summary")
    if isinstance(splits, dict):
        split_sig: dict[str, Any] = {}
        for part in ("validation", "test"):
            p_info = splits.get(part)
            if isinstance(p_info, dict) and any(
                p_info.get(k) is not None for k in ("start_utc", "end_utc", "rows")
            ):
                split_sig[part] = {
                    "start_utc": p_info.get("start_utc"),
                    "end_utc": p_info.get("end_utc"),
                    "rows": p_info.get("rows"),
                }
        if split_sig:
            window["split_summary"] = split_sig
    return window


def check_persistence_alignment(
    candidate_metadata: dict[str, Any],
    persistence_metadata: dict[str, Any],
) -> str | None:
    """Return None if persistence artifact aligns with candidate baseline/window, else reason."""
    ref_version = _extract_baseline_version(candidate_metadata)
    pers_version = str(persistence_metadata.get("model_version") or "").strip() or None
    if ref_version is not None:
        if pers_version is None or pers_version != ref_version:
            return (
                f"Candidate metadata references persistence baseline version {ref_version!r}, "
                f"which does not match loaded baseline version {pers_version!r}."
            )

    cand_window = _extract_eval_window(candidate_metadata)
    pers_window = _extract_eval_window(persistence_metadata)
    if cand_window or pers_window:
        if cand_window != pers_window:
            return (
                "Persistence baseline evaluation window/splits do not match candidate metadata; "
                "refusing comparison against misaligned baseline."
            )
    return None


def load_aligned_persistence_metadata(
    store: Any,
    *,
    source_type: str,
    candidate_metadata: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    """Load the exact saved persistence baseline metadata aligned to candidate_metadata."""
    model_dir = Path(store.model_root(source_type, "persistence"))
    if not model_dir.exists():
        return None, (
            f"No saved persistence baseline artifacts exist for source_type={source_type!r}."
        )

    candidates: list[dict[str, Any]] = []
    seen_versions: set[str] = set()

    latest_path = model_dir / "latest.json"
    if latest_path.exists():
        try:
            latest_ptr = json.loads(latest_path.read_text(encoding="utf-8"))
            latest_ver = str(latest_ptr.get("model_version") or "").strip()
            if latest_ver:
                meta_file = model_dir / latest_ver / "metadata.json"
                if meta_file.exists():
                    meta_obj = json.loads(meta_file.read_text(encoding="utf-8"))
                    if isinstance(meta_obj, dict):
                        candidates.append(meta_obj)
                        seen_versions.add(latest_ver)
        except (OSError, json.JSONDecodeError):
            pass

    version_dirs = sorted(
        (p for p in model_dir.iterdir() if p.is_dir()),
        key=lambda p: p.name,
        reverse=True,
    )
    for vdir in version_dirs:
        if vdir.name in seen_versions:
            continue
        meta_file = vdir / "metadata.json"
        if not meta_file.exists():
            continue
        try:
            meta_obj = json.loads(meta_file.read_text(encoding="utf-8"))
            if isinstance(meta_obj, dict):
                candidates.append(meta_obj)
                seen_versions.add(vdir.name)
        except (OSError, json.JSONDecodeError):
            continue

    if not candidates:
        return None, (
            f"No valid persistence baseline metadata could be read for source_type={source_type!r}."
        )

    ref_version = _extract_baseline_version(candidate_metadata)
    if ref_version is not None:
        matched = [
            c for c in candidates if str(c.get("model_version") or "").strip() == ref_version
        ]
        if not matched:
            return None, (
                f"Referenced persistence baseline version {ref_version!r} was not found under "
                f"source_type={source_type!r}."
            )
        err = check_persistence_alignment(candidate_metadata, matched[0])
        return (None, err) if err else (matched[0], None)

    for cand in candidates:
        if check_persistence_alignment(candidate_metadata, cand) is None:
            return cand, None

    return None, (
        "No saved persistence baseline matches the candidate artifact's evaluation window/splits; "
        "exact baseline alignment could not be established."
    )


def assess_artifact_from_store(
    store: Any,
    *,
    source_type: str,
    model_name: str,
    metadata: dict[str, Any],
    min_val_samples: int = 15,
    min_test_samples: int = 30,
    configured_zone_ids: Sequence[str] | None = None,
) -> ModelQualityAssessment:
    """Shared helper to resolve aligned persistence baseline from store and assess quality."""
    if model_name == "persistence":
        return assess_artifact_quality(
            metadata,
            min_val_samples=min_val_samples,
            min_test_samples=min_test_samples,
            configured_zone_ids=configured_zone_ids,
        )

    pers_meta, alignment_err = load_aligned_persistence_metadata(
        store,
        source_type=source_type,
        candidate_metadata=metadata,
    )
    return assess_artifact_quality(
        metadata,
        persistence_metadata=pers_meta,
        baseline_alignment_error=alignment_err,
        min_val_samples=min_val_samples,
        min_test_samples=min_test_samples,
        configured_zone_ids=configured_zone_ids,
    )


def assess_artifact_quality(
    metadata: dict[str, Any],
    *,
    persistence_metadata: dict[str, Any] | None = None,
    baseline_alignment_error: str | None = None,
    min_val_samples: int = 15,
    min_test_samples: int = 30,
    configured_zone_ids: Sequence[str] | None = None,
    require_full_zone_coverage: bool = True,
) -> ModelQualityAssessment:
    """Evaluate whether a trained model artifact satisfies M12 production quality criteria."""
    model_name = str(metadata.get("model_name") or "").strip()
    expected_zones = sorted(configured_zone_ids or ZONES_BY_ID.keys())
    raw_zones = metadata.get("zones_trained")
    zones_trained = (
        sorted({str(z).strip() for z in raw_zones if str(z).strip()})
        if isinstance(raw_zones, (list, tuple, set))
        else []
    )
    zone_coverage_known = len(zones_trained) > 0
    uncovered_zones = (
        [z for z in expected_zones if z not in set(zones_trained)]
        if zone_coverage_known
        else list(expected_zones)
    )

    warnings: list[str] = []
    if not zone_coverage_known:
        warnings.append(
            "Artifact metadata is missing or empty 'zones_trained'; zone coverage is unknown."
        )
    elif uncovered_zones:
        warnings.append(
            f"Artifact was not trained on uncovered zone(s): {', '.join(uncovered_zones)}."
        )

    is_sufficient = bool(metadata.get("is_dataset_sufficient", False))
    if not is_sufficient:
        return ModelQualityAssessment(
            quality_status="insufficient_data",
            production_eligible=False,
            pilot_eligible=False,
            reasons=[
                "Artifact was trained on insufficient historical data; blocked from production use."
            ],
            warnings=warnings,
            zones_trained=zones_trained,
            uncovered_zones=uncovered_zones,
        )

    if model_name == "persistence":
        return ModelQualityAssessment(
            quality_status="benchmark_only",
            production_eligible=False,
            pilot_eligible=False,
            reasons=[
                "Persistence baseline is retained as a benchmark reference only and is not production eligible."
            ],
            warnings=warnings,
            zones_trained=zones_trained,
            uncovered_zones=uncovered_zones,
        )

    eval_block = metadata.get("evaluation_metrics") or {}
    val_metrics = eval_block.get("validation") if isinstance(eval_block, dict) else None
    test_metrics = eval_block.get("test") if isinstance(eval_block, dict) else None
    if not isinstance(test_metrics, dict) or not isinstance(val_metrics, dict):
        return ModelQualityAssessment(
            quality_status="invalid_metadata",
            production_eligible=False,
            pilot_eligible=False,
            reasons=["Artifact metadata is missing required validation or test evaluation metrics."],
            warnings=warnings,
            zones_trained=zones_trained,
            uncovered_zones=uncovered_zones,
        )

    val_n = int(val_metrics.get("sample_count") or 0)
    test_n = int(test_metrics.get("sample_count") or 0)
    val_mae = _safe_float(val_metrics.get("mae"))
    val_rmse = _safe_float(val_metrics.get("rmse"))
    val_r2 = _safe_float(val_metrics.get("r2"))
    test_mae = _safe_float(test_metrics.get("mae"))
    test_rmse = _safe_float(test_metrics.get("rmse"))
    test_r2 = _safe_float(test_metrics.get("r2"))

    reasons: list[str] = []
    if not zone_coverage_known:
        reasons.append(
            "Artifact metadata is missing or empty 'zones_trained'; cannot verify zone coverage."
        )
    if val_n < min_val_samples:
        reasons.append(f"Validation sample count ({val_n}) < minimum ({min_val_samples}).")
    if test_n < min_test_samples:
        reasons.append(f"Test sample count ({test_n}) < minimum ({min_test_samples}).")
    if test_mae is None or test_rmse is None or val_mae is None or val_rmse is None:
        reasons.append("Validation or test MAE/RMSE metrics are missing.")
    if test_r2 is None or test_r2 <= 0.0:
        reasons.append(
            f"Test R^2 ({test_r2}) must be strictly positive."
            if test_r2 is not None
            else "Test R^2 is missing."
        )

    # Verify persistence baseline version and evaluation window alignment before accepting comparisons.
    ref_baseline_version = _extract_baseline_version(metadata)
    effective_alignment_err = baseline_alignment_error
    if effective_alignment_err is None and persistence_metadata is not None:
        effective_alignment_err = check_persistence_alignment(metadata, persistence_metadata)
    elif (
        effective_alignment_err is None
        and persistence_metadata is None
        and ref_baseline_version is not None
    ):
        effective_alignment_err = (
            f"Candidate references persistence baseline version {ref_baseline_version!r}, "
            "which was not provided for verification; baseline comparison unavailable."
        )

    if effective_alignment_err is not None:
        reasons.append(effective_alignment_err)
    else:
        test_mae_delta = _safe_float(test_metrics.get("mae_delta_vs_persistence"))
        val_mae_delta = _safe_float(val_metrics.get("mae_delta_vs_persistence"))
        if persistence_metadata and isinstance(persistence_metadata.get("evaluation_metrics"), dict):
            pers_eval = persistence_metadata["evaluation_metrics"]
            if test_mae_delta is None and test_mae is not None and isinstance(pers_eval.get("test"), dict):
                pers_test_mae = _safe_float(pers_eval["test"].get("mae"))
                if pers_test_mae is not None:
                    test_mae_delta = round(test_mae - pers_test_mae, 4)
            if val_mae_delta is None and val_mae is not None and isinstance(pers_eval.get("validation"), dict):
                pers_val_mae = _safe_float(pers_eval["validation"].get("mae"))
                if pers_val_mae is not None:
                    val_mae_delta = round(val_mae - pers_val_mae, 4)

        if test_mae_delta is None:
            reasons.append("Persistence baseline test MAE comparison is unavailable.")
        elif test_mae_delta >= 0.0:
            reasons.append(
                f"Test MAE did not outperform persistence (delta={test_mae_delta:+.4f} ug/m3)."
            )

        if val_mae_delta is None:
            reasons.append("Persistence baseline validation MAE comparison is unavailable.")
        elif val_mae_delta >= 0.0:
            reasons.append(
                f"Validation MAE did not outperform persistence (delta={val_mae_delta:+.4f} ug/m3)."
            )

    if reasons:
        return ModelQualityAssessment(
            quality_status="failed_quality_gate",
            production_eligible=False,
            pilot_eligible=False,
            reasons=reasons,
            warnings=warnings,
            zones_trained=zones_trained,
            uncovered_zones=uncovered_zones,
        )

    # Metric & baseline gates passed; enforce zone coverage policy and validation R^2 threshold.
    partial_coverage = bool(require_full_zone_coverage and uncovered_zones)
    if val_r2 is not None and val_r2 > 0.0 and not partial_coverage:
        return ModelQualityAssessment(
            quality_status="validated_production",
            production_eligible=True,
            pilot_eligible=True,
            reasons=[],
            warnings=warnings,
            zones_trained=zones_trained,
            uncovered_zones=uncovered_zones,
        )

    if val_r2 is not None and val_r2 > -0.05:
        pilot_reasons: list[str] = []
        if val_r2 <= 0.0:
            pilot_reasons.append(
                f"Validation R^2 ({val_r2:.4f}) is borderline (<= 0.0) while test R^2 ({test_r2:.4f}) "
                "and MAE outperform persistence; marked early_pilot until validation stabilizes."
            )
        if partial_coverage:
            pilot_reasons.append(
                f"Partial zone coverage ({len(zones_trained)}/{len(expected_zones)}): missing "
                f"{', '.join(uncovered_zones)}; blocked from validated_production until full coverage is achieved."
            )
        return ModelQualityAssessment(
            quality_status="early_pilot",
            production_eligible=False,
            pilot_eligible=True,
            reasons=pilot_reasons,
            warnings=list(dict.fromkeys([*warnings, *pilot_reasons])),
            zones_trained=zones_trained,
            uncovered_zones=uncovered_zones,
        )

    return ModelQualityAssessment(
        quality_status="failed_quality_gate",
        production_eligible=False,
        pilot_eligible=False,
        reasons=[
            f"Validation R^2 ({val_r2}) is unacceptable (<= -0.05)."
            if val_r2 is not None
            else "Validation R^2 is missing."
        ],
        warnings=warnings,
        zones_trained=zones_trained,
        uncovered_zones=uncovered_zones,
    )
