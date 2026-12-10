"""Orchestration, report generation, and history queries for AirPulse M7 monitoring."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import tempfile
from typing import Any

import pandas as pd

from backend.app.config import Settings, get_settings
from backend.app.config.zones import ZONES_BY_ID
from backend.app.models.data import VALID_SOURCE_TYPES, validate_source_type
from backend.app.models.predictor import PredictionResult
from backend.app.monitoring.data_quality import (
    DataQualityResult,
    _scope_source_dataframe,
    evaluate_data_quality,
)
from backend.app.monitoring.drift import (
    DriftReport,
    evaluate_feature_drift,
    split_reference_and_current,
)
from backend.app.monitoring.model_health import (
    ModelHealthSummary,
    evaluate_model_health,
)
from backend.app.monitoring.prediction_monitor import (
    PredictionHealthResult,
    evaluate_prediction_health,
    load_prediction_history,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MonitoringConfig:
    """Thresholds controlling data quality, drift detection, and sufficiency checks."""

    horizon_hours: int = 3
    min_sufficient_hours: int = 72
    staleness_hours: float = 6.0
    psi_warning_threshold: float = 0.1
    psi_critical_threshold: float = 0.25
    min_drift_reference_samples: int = 30
    min_drift_current_samples: int = 20
    min_zone_drift_samples: int = 20
    min_drift_reference_hours: int = 24
    min_drift_current_hours: int = 24


@dataclass
class SourceMonitoringReport:
    """Complete machine- and human-readable monitoring output for one source type."""

    monitoring_timestamp_utc: str
    source_type: str
    overall_status: str  # healthy | warning | critical | insufficient_data
    data_sufficiency: dict[str, Any]
    data_quality: DataQualityResult
    drift: DriftReport
    prediction_health: PredictionHealthResult
    model_health: ModelHealthSummary
    zones: dict[str, dict[str, Any]]
    accuracy_evaluation_status: str
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    report_json_path: Path | None = None
    report_markdown_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize monitoring report cleanly for FastAPI, Streamlit, and files."""
        return {
            "monitoring_timestamp_utc": self.monitoring_timestamp_utc,
            "source_type": self.source_type,
            "overall_status": self.overall_status,
            "accuracy_evaluation_status": self.accuracy_evaluation_status,
            "data_sufficiency": self.data_sufficiency,
            "data_quality": self.data_quality.to_dict(),
            "drift": self.drift.to_dict(),
            "prediction_health": self.prediction_health.to_dict(),
            "model_health": self.model_health.to_dict(),
            "zones": self.zones,
            "warnings": self.warnings,
            "errors": self.errors,
            "recommendations": self.recommendations,
            "report_json_path": str(self.report_json_path) if self.report_json_path else None,
            "report_markdown_path": (
                str(self.report_markdown_path) if self.report_markdown_path else None
            ),
        }


def _atomic_write_text(target_path: Path, content: str) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_path.parent,
            prefix=".tmp_",
            suffix=target_path.suffix,
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
        return target_path
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def render_monitoring_markdown(report: SourceMonitoringReport) -> str:
    """Format a concise human-readable Markdown monitoring summary."""
    suff = report.data_sufficiency
    dq = report.data_quality
    dr = report.drift
    ph = report.prediction_health
    mh = report.model_health

    lines = [
        f"# AirPulse Model Monitoring Report — `{report.source_type}`",
        "",
        f"- **Generated UTC:** `{report.monitoring_timestamp_utc}`",
        f"- **Source Type:** `{report.source_type}`",
        f"- **Overall Status:** `{report.overall_status}`",
        f"- **Accuracy Evaluation Status:** `{report.accuracy_evaluation_status}`",
        "",
        "## 1. Data Sufficiency",
        f"- **Status:** `{suff['status']}` (`is_sufficient={suff['is_sufficient']}`)",
        f"- **Observed Distinct Hours:** `{suff['observed_distinct_hours']}` / `{suff['required_hours']}`h threshold",
        f"- **Valid 3h Target Rows:** `{suff['valid_target_rows']}` (of `{dq.total_rows}` total rows)",
        "",
        "## 2. Data Quality",
        f"- **Status:** `{dq.status}` | **Duplicates:** `{dq.duplicate_row_count}` | **Invalid Timestamps:** `{dq.invalid_timestamp_count}`",
        f"- **PM2.5 Issues:** missing=`{dq.missing_pm25_count}`, negative=`{dq.negative_pm25_count}`, non_finite=`{dq.non_finite_pm25_count}`",
        f"- **Freshness Age (h):** `{dq.freshness_age_hours}` (`is_stale={dq.is_stale}`)",
        f"- **Uncovered Zones ({len(dq.uncovered_zones)}/10):** {', '.join(dq.uncovered_zones) or 'none'}",
        "",
        "## 3. Feature Distribution Drift (Covariate Shift Only)",
        f"- **Status:** `{dr.status}` (`drift_detected={dr.drift_detected}`)",
        f"- **Samples:** reference=`{dr.reference_rows}`, current=`{dr.current_rows}`",
        f"- **Drifted Features:** {', '.join(dr.drifted_features) or 'none'}",
        f"- **Note:** {dr.interpretation_note}",
        "",
        "## 4. Prediction Monitoring",
        f"- **Status:** `{ph.status}` | **Count:** `{ph.prediction_count}` (invalid=`{ph.invalid_count}`, negative=`{ph.negative_count}`)",
        f"- **Summary Stats:** mean=`{ph.mean}`, median=`{ph.median}`, min=`{ph.min_value}`, max=`{ph.max_value}`",
        "",
        "## 5. Model & Artifact Health",
        f"- **Status:** `{mh.status}` | **Available:** `{mh.available_model_count}` | **Production Eligible:** `{mh.production_eligible_count}`",
        f"- **Degradation Status:** `{mh.degradation_status}`",
        "",
        "## 6. Zone Summary",
        "",
        "| Zone ID | Rows | Hours | Quality Status | Zone Drift Status | Predictions |",
        "|---|---:|---:|---|---|---:|",
    ]
    for zid, zinfo in sorted(report.zones.items()):
        lines.append(
            f"| `{zid}` | {zinfo['row_count']} | {zinfo['distinct_hours']} | "
            f"{zinfo['data_quality_status']} | {zinfo['drift_status']} | {zinfo['prediction_count']} |"
        )

    if report.errors:
        lines.extend(["", "## Errors", *[f"- {err}" for err in report.errors]])
    if report.warnings:
        lines.extend(["", "## Warnings", *[f"- {warn}" for warn in report.warnings]])
    if report.recommendations:
        lines.extend(["", "## Recommendations", *[f"- {rec}" for rec in report.recommendations]])

    lines.append("")
    return "\n".join(lines)


def _dedupe_messages(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for msg in items:
        cleaned = str(msg).strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            ordered.append(cleaned)
    return ordered


class ModelMonitoringService:
    """Reusable M7 model monitoring orchestration service."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        models_dir: str | Path | None = None,
        output_dir: str | Path | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.models_dir = Path(models_dir or self.settings.model_artifacts_dir)
        self.output_dir = Path(output_dir or self.settings.model_monitoring_dir)

    def _default_config(self) -> MonitoringConfig:
        return MonitoringConfig(
            horizon_hours=self.settings.forecast_horizon_hours,
            min_sufficient_hours=self.settings.forecast_min_sufficient_hours,
            staleness_hours=self.settings.monitoring_staleness_hours,
            psi_warning_threshold=self.settings.monitoring_drift_psi_warning,
            psi_critical_threshold=self.settings.monitoring_drift_psi_critical,
            min_drift_reference_samples=self.settings.monitoring_min_drift_ref_samples,
            min_drift_current_samples=self.settings.monitoring_min_drift_curr_samples,
        )

    def monitor_source_type(
        self,
        df: pd.DataFrame,
        *,
        source_type: str,
        reference_df: pd.DataFrame | None = None,
        current_df: pd.DataFrame | None = None,
        predictions: pd.DataFrame | Sequence[PredictionResult | dict[str, Any]] | None = None,
        reference_predictions: pd.DataFrame | Sequence[PredictionResult | dict[str, Any]] | None = None,
        config: MonitoringConfig | None = None,
        now_utc: datetime | None = None,
        save_outputs: bool = True,
        require_single_source_type: bool = False,
    ) -> SourceMonitoringReport:
        """Run end-to-end monitoring for one strictly isolated `source_type`."""
        resolved_source_type = validate_source_type(source_type)
        cfg = config or self._default_config()
        resolved_now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        now_iso = resolved_now.isoformat()

        # 1. Data quality audit (raises SourceTypeError if require_single_source_type=True on mixed frame)
        quality = evaluate_data_quality(
            df,
            source_type=resolved_source_type,
            horizon_hours=cfg.horizon_hours,
            staleness_threshold_hours=cfg.staleness_hours,
            now_utc=resolved_now,
            require_single_source_type=require_single_source_type,
        )
        scoped_df = _scope_source_dataframe(df, source_type=resolved_source_type)

        # 2. Data sufficiency check
        target_col = f"target_pm2_5_{cfg.horizon_hours}h"
        valid_target_rows = (
            int(pd.to_numeric(scoped_df[target_col], errors="coerce").notna().sum())
            if not scoped_df.empty and target_col in scoped_df.columns
            else 0
        )
        is_sufficient = (
            quality.distinct_timestamps >= cfg.min_sufficient_hours
            and valid_target_rows > 0
        )
        suff_warnings: list[str] = []
        if quality.distinct_timestamps < cfg.min_sufficient_hours:
            suff_warnings.append(
                f"Distinct observed hours ({quality.distinct_timestamps}) for {resolved_source_type} "
                f"< required {cfg.min_sufficient_hours}h threshold (14-30 days recommended)."
            )
        if valid_target_rows == 0:
            suff_warnings.append(
                f"No valid {target_col} ground-truth rows exist for {resolved_source_type}."
            )

        data_sufficiency: dict[str, Any] = {
            "status": "sufficient" if is_sufficient else "insufficient_data",
            "is_sufficient": is_sufficient,
            "required_hours": cfg.min_sufficient_hours,
            "observed_distinct_hours": quality.distinct_timestamps,
            "total_rows": quality.total_rows,
            "valid_target_rows": valid_target_rows,
            "warnings": suff_warnings,
        }

        # 3. Feature distribution drift (never claims accuracy degradation)
        if reference_df is not None and current_df is not None:
            ref_slice = reference_df
            curr_slice = current_df
        else:
            ref_slice, curr_slice = split_reference_and_current(
                scoped_df,
                source_type=resolved_source_type,
            )

        drift = evaluate_feature_drift(
            ref_slice,
            curr_slice,
            source_type=resolved_source_type,
            psi_warning_threshold=cfg.psi_warning_threshold,
            psi_critical_threshold=cfg.psi_critical_threshold,
            min_reference_samples=cfg.min_drift_reference_samples,
            min_current_samples=cfg.min_drift_current_samples,
            min_zone_samples=cfg.min_zone_drift_samples,
            min_reference_hours=cfg.min_drift_reference_hours,
            min_current_hours=cfg.min_drift_current_hours,
        )

        # 4. Prediction monitoring (uses real logs/input only; never fabricates predictions)
        pred_warnings: list[str] = []
        if predictions is None:
            pred_df, load_warns = load_prediction_history(
                self.output_dir,
                source_type=resolved_source_type,
            )
            pred_warnings.extend(load_warns)
            active_predictions: Any = pred_df
        else:
            active_predictions = predictions

        prediction_health = evaluate_prediction_health(
            active_predictions,
            source_type=resolved_source_type,
            reference_predictions=reference_predictions,
            psi_warning_threshold=cfg.psi_warning_threshold,
            psi_critical_threshold=cfg.psi_critical_threshold,
            min_shift_samples=cfg.min_drift_current_samples,
        )
        prediction_health.warnings = _dedupe_messages([*pred_warnings, *prediction_health.warnings])

        # 5. Model artifact and eligibility health
        model_health = evaluate_model_health(
            source_type=resolved_source_type,
            models_dir=self.models_dir,
            input_df=scoped_df,
        )

        # 6. Per-zone consolidated summary
        zones: dict[str, dict[str, Any]] = {}
        for zid, zone in sorted(ZONES_BY_ID.items()):
            q_zone = quality.zone_coverage.get(zid, {})
            d_zone = drift.zone_drift.get(zid, {})
            p_zone = prediction_health.by_zone.get(zid, {})
            zones[zid] = {
                "zone_id": zid,
                "zone_name": zone.name,
                "row_count": int(q_zone.get("row_count", 0)),
                "distinct_hours": int(q_zone.get("distinct_hours", 0)),
                "earliest_utc": q_zone.get("earliest_utc"),
                "latest_utc": q_zone.get("latest_utc"),
                "data_quality_status": q_zone.get("data_quality_status", "insufficient_data"),
                "drift_status": d_zone.get("status", "insufficient_data"),
                "pm2_5_psi": d_zone.get("pm2_5_psi"),
                "prediction_count": int(p_zone.get("prediction_count", 0)),
                "prediction_mean": p_zone.get("mean"),
                "prediction_invalid_count": int(p_zone.get("invalid_count", 0)),
                "prediction_negative_count": int(p_zone.get("negative_count", 0)),
            }

        # Combine diagnostics transparently without conflating quality, drift, or performance
        errors = _dedupe_messages(
            [
                *quality.errors,
                *prediction_health.errors,
                *model_health.errors,
            ]
        )
        warnings = _dedupe_messages(
            [
                *suff_warnings,
                *quality.warnings,
                *drift.warnings,
                *prediction_health.warnings,
                *model_health.warnings,
            ]
        )

        recommendations: list[str] = []
        if not is_sufficient:
            recommendations.append(
                f"Keep automated {resolved_source_type} collection running until at least "
                f"{cfg.min_sufficient_hours} distinct hours (14-30 days recommended) accumulate."
            )
        if quality.uncovered_zones:
            recommendations.append(
                f"Review sensor/coverage gaps for zones with 0 observations: {quality.uncovered_zones}."
            )
        if drift.drifted_features:
            recommendations.append(
                f"Investigate covariate shift in {drift.drifted_features}; collect labeled future "
                "targets before deciding whether retraining is needed."
            )
        if model_health.production_eligible_count == 0:
            recommendations.append(
                f"Do not promote {resolved_source_type} models to production until sufficient history "
                "and valid chronological test evaluation exist."
            )
        if prediction_health.status == "no_predictions":
            recommendations.append(
                "No logged prediction outputs yet; prediction distribution checks will activate once predictions are recorded."
            )

        accuracy_status = (
            "validated_baseline_available"
            if is_sufficient and model_health.production_eligible_count > 0
            else "insufficient_ground_truth_history"
        )

        if errors:
            overall_status = "critical"
        elif not is_sufficient or quality.status == "insufficient_data":
            overall_status = "insufficient_data"
        elif (
            quality.status == "warning"
            or drift.status in ("moderate_drift", "significant_drift")
            or prediction_health.status == "warning"
            or model_health.status in ("warning", "unvalidated_artifacts", "no_artifacts")
        ):
            overall_status = "warning"
        else:
            overall_status = "healthy"

        report = SourceMonitoringReport(
            monitoring_timestamp_utc=now_iso,
            source_type=resolved_source_type,
            overall_status=overall_status,
            data_sufficiency=data_sufficiency,
            data_quality=quality,
            drift=drift,
            prediction_health=prediction_health,
            model_health=model_health,
            zones=zones,
            accuracy_evaluation_status=accuracy_status,
            warnings=warnings,
            errors=errors,
            recommendations=recommendations,
        )

        if save_outputs:
            ts_tag = resolved_now.strftime("%Y%m%dT%H%M%SZ")
            json_path = _atomic_write_text(
                self.output_dir / f"model_monitoring_{resolved_source_type}_{ts_tag}.json",
                json.dumps(report.to_dict(), indent=2) + "\n",
            )
            md_path = _atomic_write_text(
                self.output_dir / f"model_monitoring_{resolved_source_type}_{ts_tag}.md",
                render_monitoring_markdown(report),
            )
            report.report_json_path = json_path
            report.report_markdown_path = md_path

        return report

    def monitor_all_sources(
        self,
        df: pd.DataFrame,
        *,
        config: MonitoringConfig | None = None,
        now_utc: datetime | None = None,
        save_outputs: bool = True,
    ) -> dict[str, SourceMonitoringReport]:
        """Monitor `ground_observation` and `model_forecast` strictly independently."""
        resolved_now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        results: dict[str, SourceMonitoringReport] = {}
        for source_type in VALID_SOURCE_TYPES:
            results[source_type] = self.monitor_source_type(
                df,
                source_type=source_type,
                config=config,
                now_utc=resolved_now,
                save_outputs=save_outputs,
                require_single_source_type=False,
            )
        return results

    def list_monitoring_reports(
        self,
        *,
        source_type: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """List saved JSON monitoring reports newest first."""
        if not self.output_dir.exists():
            return []
        pattern = (
            f"model_monitoring_{validate_source_type(source_type)}_*.json"
            if source_type
            else "model_monitoring_*.json"
        )
        files = sorted(self.output_dir.glob(pattern), key=lambda p: p.name, reverse=True)
        summaries: list[dict[str, Any]] = []
        for path in files[:limit]:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                summaries.append(
                    {
                        "file": str(path),
                        "monitoring_timestamp_utc": payload.get("monitoring_timestamp_utc"),
                        "source_type": payload.get("source_type"),
                        "overall_status": payload.get("overall_status"),
                        "data_sufficiency_status": (payload.get("data_sufficiency") or {}).get("status"),
                        "data_quality_status": (payload.get("data_quality") or {}).get("status"),
                        "drift_status": (payload.get("drift") or {}).get("status"),
                        "prediction_status": (payload.get("prediction_health") or {}).get("status"),
                        "model_health_status": (payload.get("model_health") or {}).get("status"),
                        "warning_count": len(payload.get("warnings") or []),
                        "error_count": len(payload.get("errors") or []),
                    }
                )
            except (OSError, json.JSONDecodeError) as exc:
                summaries.append(
                    {
                        "file": str(path),
                        "error": f"Failed to read report JSON: {exc}",
                    }
                )
        return summaries

    def load_latest_report(self, *, source_type: str) -> dict[str, Any] | None:
        """Load the most recent full JSON report for a given `source_type`."""
        validated = validate_source_type(source_type)
        if not self.output_dir.exists():
            return None
        files = sorted(
            self.output_dir.glob(f"model_monitoring_{validated}_*.json"),
            key=lambda p: p.name,
            reverse=True,
        )
        for path in files:
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
        return None
