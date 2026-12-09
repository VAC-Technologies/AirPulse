"""Exploratory Data Analysis (EDA) over AirPulse Gold tables."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sqlalchemy import Engine  # noqa: E402

from backend.app.config import Settings, get_settings
from backend.app.database.connection import (
    create_db_engine,
    create_session_factory,
    session_scope,
)
from backend.app.database.repositories import (
    fetch_gold_hourly_air_quality,
    fetch_gold_hourly_weather,
    fetch_silver_quality_overview,
)

logger = logging.getLogger(__name__)

_IST_TZ = "Asia/Kolkata"
_WEEKDAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


@dataclass
class EDAReport:
    """Structured output returned after executing Gold EDA."""

    generated_at_utc: datetime
    output_dir: Path
    summary: dict[str, Any]
    report_markdown_path: Path
    report_json_path: Path
    generated_plots: list[Path] = field(default_factory=list)


def _to_utc_ts(dt: datetime) -> pd.Timestamp:
    if dt.tzinfo is None:
        return pd.Timestamp(dt.replace(tzinfo=timezone.utc))
    return pd.Timestamp(dt.astimezone(timezone.utc))


def _aq_records_to_df(rows: Sequence[Any]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(
            columns=[
                "zone_id",
                "zone_name",
                "hour_utc",
                "parameter",
                "unit",
                "source",
                "source_type",
                "avg_value",
                "min_value",
                "max_value",
                "measurement_count",
                "missing_count",
                "completeness_ratio",
                "data_quality_flag",
            ]
        )
    data = [
        {
            "zone_id": r.zone_id,
            "zone_name": r.zone_name,
            "hour_utc": _to_utc_ts(r.hour_utc),
            "parameter": r.parameter,
            "unit": r.unit,
            "source": r.source,
            "source_type": r.source_type,
            "avg_value": r.avg_value,
            "min_value": r.min_value,
            "max_value": r.max_value,
            "measurement_count": r.measurement_count,
            "missing_count": r.missing_count,
            "completeness_ratio": r.completeness_ratio,
            "data_quality_flag": r.data_quality_flag,
        }
        for r in rows
    ]
    df = pd.DataFrame(data)
    df["hour_ist"] = df["hour_utc"].dt.tz_convert(_IST_TZ)
    df["ist_hour_of_day"] = df["hour_ist"].dt.hour
    df["ist_date"] = df["hour_ist"].dt.date.astype(str)
    df["ist_weekday"] = df["hour_ist"].dt.day_name()
    df["is_weekend"] = df["hour_ist"].dt.weekday >= 5
    return df


def _weather_records_to_df(rows: Sequence[Any]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(
            columns=[
                "zone_id",
                "zone_name",
                "hour_utc",
                "parameter",
                "unit",
                "source",
                "source_type",
                "avg_value",
                "measurement_count",
                "missing_count",
            ]
        )
    data = [
        {
            "zone_id": r.zone_id,
            "zone_name": r.zone_name,
            "hour_utc": _to_utc_ts(r.hour_utc),
            "parameter": r.parameter,
            "unit": r.unit,
            "source": r.source,
            "source_type": r.source_type,
            "avg_value": r.avg_value,
            "measurement_count": r.measurement_count,
            "missing_count": r.missing_count,
        }
        for r in rows
    ]
    return pd.DataFrame(data)


def _describe_series(series: pd.Series) -> dict[str, float | int | None]:
    clean = series.dropna()
    if clean.empty:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "p25": None,
            "median": None,
            "p75": None,
            "max": None,
        }
    return {
        "count": int(clean.count()),
        "mean": round(float(clean.mean()), 4),
        "std": round(float(clean.std(ddof=1)), 4) if len(clean) > 1 else 0.0,
        "min": round(float(clean.min()), 4),
        "p25": round(float(clean.quantile(0.25)), 4),
        "median": round(float(clean.median()), 4),
        "p75": round(float(clean.quantile(0.75)), 4),
        "max": round(float(clean.max()), 4),
    }


def _compute_coverage_and_gaps(df: pd.DataFrame) -> list[dict[str, Any]]:
    if df.empty:
        return []
    coverage: list[dict[str, Any]] = []
    grouped = df.groupby(["zone_id", "source", "source_type", "parameter"], sort=True)
    for (zone_id, source, source_type, parameter), grp in grouped:
        unique_hours = grp["hour_utc"].drop_duplicates().sort_values()
        min_hr = unique_hours.iloc[0]
        max_hr = unique_hours.iloc[-1]
        expected_span_hours = int(((max_hr - min_hr).total_seconds() // 3600) + 1)
        observed_hours = int(len(unique_hours))
        missing_hours_in_span = max(0, expected_span_hours - observed_hours)
        duplicate_hour_rows = int(len(grp) - observed_hours)
        coverage.append(
            {
                "zone_id": zone_id,
                "source": source,
                "source_type": source_type,
                "parameter": parameter,
                "start_utc": min_hr.isoformat(),
                "end_utc": max_hr.isoformat(),
                "distinct_hours": observed_hours,
                "span_hours": expected_span_hours,
                "missing_hours_in_span": missing_hours_in_span,
                "duplicate_hour_rows": duplicate_hour_rows,
            }
        )
    return coverage


class GoldEDAAnalyzer:
    """Computes exploratory statistics and renders Matplotlib/Seaborn charts from Gold data."""

    def __init__(
        self,
        *,
        engine: Engine | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.engine = engine or create_db_engine(self.settings.database_url)
        self.session_factory = create_session_factory(self.engine)

    def analyze(
        self,
        *,
        output_dir: str | Path | None = None,
        sources: Sequence[str] | None = None,
        source_types: Sequence[str] | None = None,
        zones: Sequence[str] | None = None,
        generate_plots: bool = True,
    ) -> EDAReport:
        """Execute EDA across Gold tables and write JSON, Markdown, and PNG artifacts."""
        resolved_out = Path(output_dir or self.settings.eda_output_dir)
        resolved_out.mkdir(parents=True, exist_ok=True)
        generated_at = datetime.now(timezone.utc)

        with session_scope(self.session_factory) as session:
            aq_rows = fetch_gold_hourly_air_quality(
                session,
                sources=sources,
                source_types=source_types,
                zones=zones,
            )
            weather_rows = fetch_gold_hourly_weather(
                session,
                sources=sources,
                source_types=source_types,
                zones=zones,
            )
            silver_quality = fetch_silver_quality_overview(session)

        aq_df = _aq_records_to_df(aq_rows)
        weather_df = _weather_records_to_df(weather_rows)

        summary = self._build_summary(
            generated_at=generated_at,
            aq_df=aq_df,
            weather_df=weather_df,
            silver_quality=silver_quality,
        )

        plots: list[Path] = []
        if generate_plots and not aq_df.empty:
            plots = self._render_plots(aq_df=aq_df, weather_df=weather_df, output_dir=resolved_out)

        summary["generated_plots"] = [p.name for p in plots]

        json_path = resolved_out / "eda_summary.json"
        json_path.write_text(
            json.dumps(summary, indent=2, default=str) + "\n",
            encoding="utf-8",
        )

        md_path = resolved_out / "eda_report.md"
        md_path.write_text(
            self._render_markdown(summary),
            encoding="utf-8",
        )

        logger.info(
            "EDA complete: aq_rows=%d, weather_rows=%d, plots=%d, output_dir=%s",
            len(aq_df),
            len(weather_df),
            len(plots),
            resolved_out,
        )
        return EDAReport(
            generated_at_utc=generated_at,
            output_dir=resolved_out,
            summary=summary,
            report_markdown_path=md_path,
            report_json_path=json_path,
            generated_plots=plots,
        )

    def _build_summary(
        self,
        *,
        generated_at: datetime,
        aq_df: pd.DataFrame,
        weather_df: pd.DataFrame,
        silver_quality: dict[str, Any],
    ) -> dict[str, Any]:
        if aq_df.empty and weather_df.empty:
            return {
                "generated_at_utc": generated_at.isoformat(),
                "has_data": False,
                "gold_air_quality_rows": 0,
                "gold_weather_rows": 0,
                "silver_quality_overview": silver_quality,
                "message": "No Gold records available yet. Run ingestion and Medallion pipeline first.",
                "counts_by_zone_and_parameter": [],
                "data_availability_by_source": [],
                "pm_distributions": [],
                "hourly_pm25_patterns": [],
                "weekday_weekend_pm25": [],
                "zone_pm25_comparison": [],
                "weather_pm25_correlations": [],
                "missing_value_analysis": [],
                "timestamp_coverage": [],
            }

        counts_by_zone_param = []
        if not aq_df.empty:
            for (zone_id, param, source, source_type, unit), grp in aq_df.groupby(
                ["zone_id", "parameter", "source", "source_type", "unit"],
                sort=True,
            ):
                counts_by_zone_param.append(
                    {
                        "table": "gold_hourly_air_quality",
                        "zone_id": zone_id,
                        "parameter": param,
                        "source": source,
                        "source_type": source_type,
                        "unit": unit,
                        "hour_rows": int(len(grp)),
                        "valid_measurements": int(grp["measurement_count"].sum()),
                        "missing_measurements": int(grp["missing_count"].sum()),
                    }
                )
        if not weather_df.empty:
            for (zone_id, param, source, source_type, unit), grp in weather_df.groupby(
                ["zone_id", "parameter", "source", "source_type", "unit"],
                sort=True,
            ):
                counts_by_zone_param.append(
                    {
                        "table": "gold_hourly_weather",
                        "zone_id": zone_id,
                        "parameter": param,
                        "source": source,
                        "source_type": source_type,
                        "unit": unit,
                        "hour_rows": int(len(grp)),
                        "valid_measurements": int(grp["measurement_count"].sum()),
                        "missing_measurements": int(grp["missing_count"].sum()),
                    }
                )

        availability_by_source = []
        for table_name, df in (("air_quality", aq_df), ("weather", weather_df)):
            if df.empty:
                continue
            for (source, source_type), grp in df.groupby(["source", "source_type"], sort=True):
                availability_by_source.append(
                    {
                        "domain": table_name,
                        "source": source,
                        "source_type": source_type,
                        "zones_covered": int(grp["zone_id"].nunique()),
                        "parameters": sorted(grp["parameter"].unique().tolist()),
                        "hour_rows": int(len(grp)),
                        "valid_measurements": int(grp["measurement_count"].sum()),
                        "missing_measurements": int(grp["missing_count"].sum()),
                    }
                )

        pm_distributions = []
        if not aq_df.empty:
            pm_subset = aq_df[aq_df["parameter"].isin(["pm2_5", "pm10"])]
            for (param, source, source_type, unit), grp in pm_subset.groupby(
                ["parameter", "source", "source_type", "unit"],
                sort=True,
            ):
                pm_distributions.append(
                    {
                        "parameter": param,
                        "source": source,
                        "source_type": source_type,
                        "unit": unit,
                        **_describe_series(grp["avg_value"]),
                    }
                )

        pm25_df = (
            aq_df[aq_df["parameter"] == "pm2_5"].copy()
            if not aq_df.empty
            else pd.DataFrame()
        )

        hourly_patterns = []
        weekday_weekend = []
        zone_comparison = []
        if not pm25_df.empty:
            for (source, source_type, unit, ist_hr), grp in pm25_df.groupby(
                ["source", "source_type", "unit", "ist_hour_of_day"],
                sort=True,
            ):
                clean = grp["avg_value"].dropna()
                hourly_patterns.append(
                    {
                        "source": source,
                        "source_type": source_type,
                        "unit": unit,
                        "hour_ist": int(ist_hr),
                        "count": int(clean.count()),
                        "mean_pm2_5": round(float(clean.mean()), 4) if not clean.empty else None,
                    }
                )

            for (source, source_type, unit, is_wknd), grp in pm25_df.groupby(
                ["source", "source_type", "unit", "is_weekend"],
                sort=True,
            ):
                weekday_weekend.append(
                    {
                        "source": source,
                        "source_type": source_type,
                        "unit": unit,
                        "period_type": "weekend" if bool(is_wknd) else "weekday",
                        **_describe_series(grp["avg_value"]),
                    }
                )

            for (zone_id, source, source_type, unit), grp in pm25_df.groupby(
                ["zone_id", "source", "source_type", "unit"],
                sort=True,
            ):
                zone_comparison.append(
                    {
                        "zone_id": zone_id,
                        "source": source,
                        "source_type": source_type,
                        "unit": unit,
                        **_describe_series(grp["avg_value"]),
                    }
                )

        correlations = self._compute_weather_pm25_correlations(pm25_df=pm25_df, weather_df=weather_df)

        missing_analysis = []
        for table_name, df in (("air_quality", aq_df), ("weather", weather_df)):
            if df.empty:
                continue
            for (zone_id, param, source, source_type), grp in df.groupby(
                ["zone_id", "parameter", "source", "source_type"],
                sort=True,
            ):
                valid_cnt = int(grp["measurement_count"].sum())
                miss_cnt = int(grp["missing_count"].sum())
                total_cnt = valid_cnt + miss_cnt
                missing_analysis.append(
                    {
                        "domain": table_name,
                        "zone_id": zone_id,
                        "parameter": param,
                        "source": source,
                        "source_type": source_type,
                        "valid_count": valid_cnt,
                        "missing_count": miss_cnt,
                        "missing_pct": round((miss_cnt / total_cnt) * 100.0, 2)
                        if total_cnt > 0
                        else 0.0,
                    }
                )

        return {
            "generated_at_utc": generated_at.isoformat(),
            "has_data": True,
            "gold_air_quality_rows": int(len(aq_df)),
            "gold_weather_rows": int(len(weather_df)),
            "silver_quality_overview": silver_quality,
            "counts_by_zone_and_parameter": counts_by_zone_param,
            "data_availability_by_source": availability_by_source,
            "pm_distributions": pm_distributions,
            "hourly_pm25_patterns": hourly_patterns,
            "weekday_weekend_pm25": weekday_weekend,
            "zone_pm25_comparison": zone_comparison,
            "weather_pm25_correlations": correlations,
            "missing_value_analysis": missing_analysis,
            "timestamp_coverage": _compute_coverage_and_gaps(aq_df),
        }

    def _compute_weather_pm25_correlations(
        self,
        *,
        pm25_df: pd.DataFrame,
        weather_df: pd.DataFrame,
    ) -> list[dict[str, Any]]:
        if pm25_df.empty or weather_df.empty:
            return []

        weather_valid = weather_df.dropna(subset=["avg_value"])
        if weather_valid.empty:
            return []

        correlations: list[dict[str, Any]] = []
        weather_groups = weather_valid.groupby(["source", "source_type", "unit"], sort=True)
        for (w_source, w_source_type, w_unit), w_grp in weather_groups:
            weather_pivot = w_grp.pivot_table(
                index=["zone_id", "hour_utc"],
                columns="parameter",
                values="avg_value",
                aggfunc="mean",
            ).reset_index()
            weather_cols = [
                col for col in weather_pivot.columns if col not in ("zone_id", "hour_utc")
            ]

            for (aq_source, aq_source_type, aq_unit), grp in pm25_df.groupby(
                ["source", "source_type", "unit"],
                sort=True,
            ):
                merged = grp[["zone_id", "hour_utc", "avg_value"]].rename(
                    columns={"avg_value": "pm2_5"}
                )
                joined = merged.merge(weather_pivot, on=["zone_id", "hour_utc"], how="inner")
                for w_col in sorted(weather_cols):
                    paired = joined[["pm2_5", w_col]].dropna()
                    n_pairs = int(len(paired))
                    if n_pairs < 3 or paired["pm2_5"].nunique() < 2 or paired[w_col].nunique() < 2:
                        corr_val = None
                        note = "insufficient_or_constant_data"
                    else:
                        corr_val = round(float(paired["pm2_5"].corr(paired[w_col])), 4)
                        note = "pearson_r"
                    correlations.append(
                        {
                            "aq_source": aq_source,
                            "aq_source_type": aq_source_type,
                            "aq_unit": aq_unit,
                            "weather_source": w_source,
                            "weather_source_type": w_source_type,
                            "weather_unit": w_unit,
                            "weather_parameter": w_col,
                            "aligned_pairs": n_pairs,
                            "pearson_r": corr_val,
                            "status": note,
                        }
                    )
        return correlations

    def _render_plots(
        self,
        *,
        aq_df: pd.DataFrame,
        weather_df: pd.DataFrame,
        output_dir: Path,
    ) -> list[Path]:
        sns.set_theme(style="whitegrid")
        created: list[Path] = []

        # 1. PM2.5 & PM10 distributions split by source_type
        pm_df = aq_df[aq_df["parameter"].isin(["pm2_5", "pm10"])].dropna(subset=["avg_value"])
        if not pm_df.empty:
            fig, ax = plt.subplots(figsize=(9, 5))
            sns.boxplot(data=pm_df, x="parameter", y="avg_value", hue="source_type", ax=ax)
            ax.set_title("PM2.5 and PM10 Distributions by Source Classification")
            ax.set_xlabel("Pollutant")
            ax.set_ylabel("Concentration")
            fig.tight_layout()
            path = output_dir / "pm25_pm10_distributions.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            created.append(path)

        pm25_valid = aq_df[aq_df["parameter"] == "pm2_5"].dropna(subset=["avg_value"])
        if not pm25_valid.empty:
            # 2. Hourly PM2.5 pattern (IST)
            fig, ax = plt.subplots(figsize=(10, 5))
            sns.lineplot(
                data=pm25_valid,
                x="ist_hour_of_day",
                y="avg_value",
                hue="source_type",
                estimator="mean",
                errorbar=None,
                marker="o",
                ax=ax,
            )
            ax.set_title("Hourly PM2.5 Pattern (Asia/Kolkata)")
            ax.set_xlabel("Hour of Day (IST)")
            ax.set_ylabel("Mean PM2.5")
            ax.set_xticks(range(0, 24, 2))
            fig.tight_layout()
            path = output_dir / "hourly_pm25_pattern.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            created.append(path)

            # 3. Weekday vs weekend PM2.5
            plot_df = pm25_valid.copy()
            plot_df["day_type"] = plot_df["is_weekend"].map({False: "Weekday", True: "Weekend"})
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.boxplot(data=plot_df, x="day_type", y="avg_value", hue="source_type", ax=ax)
            ax.set_title("Weekday vs Weekend PM2.5 Comparison")
            ax.set_xlabel("Day Type (IST)")
            ax.set_ylabel("PM2.5")
            fig.tight_layout()
            path = output_dir / "weekday_vs_weekend_pm25.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            created.append(path)

            # 4. Zone-wise PM2.5 comparison
            fig, ax = plt.subplots(figsize=(11, 5))
            sns.boxplot(data=pm25_valid, x="zone_id", y="avg_value", hue="source_type", ax=ax)
            ax.set_title("Zone-Wise PM2.5 Comparison Across Bengaluru")
            ax.set_xlabel("Zone")
            ax.set_ylabel("PM2.5")
            ax.tick_params(axis="x", rotation=30)
            fig.tight_layout()
            path = output_dir / "zone_pm25_comparison.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            created.append(path)

        # 5. Weather vs PM2.5 correlation heatmap (if aligned pairs exist)
        if not pm25_valid.empty and not weather_df.empty:
            weather_valid = weather_df.dropna(subset=["avg_value"])
            if not weather_valid.empty:
                w_pivot = weather_valid.pivot_table(
                    index=["zone_id", "hour_utc"],
                    columns=["parameter", "source_type"],
                    values="avg_value",
                    aggfunc="mean",
                )
                w_pivot.columns = [f"{param}_{stype}" for param, stype in w_pivot.columns]
                pm_pivot = pm25_valid.pivot_table(
                    index=["zone_id", "hour_utc"],
                    columns="source_type",
                    values="avg_value",
                    aggfunc="mean",
                )
                pm_pivot.columns = [f"pm2_5_{col}" for col in pm_pivot.columns]
                joined = pd.concat([pm_pivot, w_pivot], axis=1, join="inner").dropna(how="all")
                if len(joined) >= 3 and joined.shape[1] >= 2:
                    corr = joined.corr(numeric_only=True)
                    if not corr.empty:
                        fig, ax = plt.subplots(figsize=(8, 6))
                        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
                        ax.set_title("Aligned PM2.5 & Weather Correlation Matrix")
                        fig.tight_layout()
                        path = output_dir / "weather_pollution_correlations.png"
                        fig.savefig(path, dpi=150)
                        plt.close(fig)
                        created.append(path)

        # 6. Missingness overview by zone
        if not aq_df.empty:
            miss_df = (
                aq_df.groupby(["zone_id", "source_type"], as_index=False)[
                    ["measurement_count", "missing_count"]
                ]
                .sum()
            )
            if not miss_df.empty:
                melted = miss_df.melt(
                    id_vars=["zone_id", "source_type"],
                    value_vars=["measurement_count", "missing_count"],
                    var_name="status",
                    value_name="count",
                )
                fig, ax = plt.subplots(figsize=(11, 5))
                sns.barplot(data=melted, x="zone_id", y="count", hue="status", ax=ax)
                ax.set_title("Gold Air-Quality Valid vs Missing Measurement Counts by Zone")
                ax.set_xlabel("Zone")
                ax.set_ylabel("Count")
                ax.tick_params(axis="x", rotation=30)
                fig.tight_layout()
                path = output_dir / "missingness_and_coverage.png"
                fig.savefig(path, dpi=150)
                plt.close(fig)
                created.append(path)

        return created

    def _render_markdown(self, summary: dict[str, Any]) -> str:
        lines = [
            "# AirPulse — Gold Exploratory Data Analysis Report",
            "",
            f"- **Generated (UTC):** {summary['generated_at_utc']}",
            f"- **Gold Air Quality Rows:** {summary['gold_air_quality_rows']}",
            f"- **Gold Weather Rows:** {summary['gold_weather_rows']}",
            "",
        ]
        if not summary.get("has_data"):
            lines.append(f"> {summary.get('message', 'No Gold data available.')}")
            return "\n".join(lines) + "\n"

        lines.extend(["## 1. Data Availability by Source & Classification", ""])
        for item in summary["data_availability_by_source"]:
            lines.append(
                f"- **{item['domain']} | {item['source']} (`{item['source_type']}`)**: "
                f"{item['zones_covered']} zone(s), {item['hour_rows']} hourly row(s), "
                f"valid={item['valid_measurements']}, missing={item['missing_measurements']}"
            )

        lines.extend(["", "## 2. PM2.5 & PM10 Distributions", ""])
        for item in summary["pm_distributions"]:
            lines.append(
                f"- **{item['parameter']} ({item['source']} / `{item['source_type']}`, {item['unit']})**: "
                f"n={item['count']}, mean={item['mean']}, median={item['median']}, "
                f"min={item['min']}, max={item['max']}"
            )

        lines.extend(["", "## 3. Silver Quality & Duplicate Overview", ""])
        sq = summary["silver_quality_overview"]
        lines.append(
            f"- Silver total={sq['silver_total_rows']}, missing={sq['silver_missing_rows']}, "
            f"rejected={sq['silver_rejected_rows']}, "
            f"medallion_duplicates_skipped={sq['medallion_duplicates_skipped_total']}"
        )

        if summary["weather_pm25_correlations"]:
            lines.extend(["", "## 4. Weather vs PM2.5 Correlations", ""])
            for corr in summary["weather_pm25_correlations"]:
                lines.append(
                    f"- **{corr['aq_source']} (`{corr['aq_source_type']}`) vs "
                    f"`{corr['weather_parameter']}`**: r={corr['pearson_r']} "
                    f"(n={corr['aligned_pairs']}, {corr['status']})"
                )

        if summary.get("generated_plots"):
            lines.extend(["", "## 5. Generated Plots", ""])
            for plot_name in summary["generated_plots"]:
                lines.append(f"- `{plot_name}`")

        return "\n".join(lines) + "\n"


def run_eda(
    *,
    engine: Engine | None = None,
    output_dir: str | Path | None = None,
    sources: Sequence[str] | None = None,
    source_types: Sequence[str] | None = None,
    zones: Sequence[str] | None = None,
    generate_plots: bool = True,
    settings: Settings | None = None,
) -> EDAReport:
    """Convenience entrypoint to run Gold EDA."""
    analyzer = GoldEDAAnalyzer(engine=engine, settings=settings)
    return analyzer.analyze(
        output_dir=output_dir,
        sources=sources,
        source_types=source_types,
        zones=zones,
        generate_plots=generate_plots,
    )
