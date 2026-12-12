"""Page 4: Model Monitoring dashboard displaying all 5 M7 pillars cleanly."""

from html import escape

import pandas as pd
import streamlit as st

from frontend.components.charts import build_drift_psi_bar_chart
from frontend.components.status import render_empty_or_unavailable_card, status_pill_html
from frontend.services.api_client import AirPulseAPIClient
from frontend.styles.theme import PALETTE
from frontend.utils.formatters import format_metric_value, format_timestamp, source_display_name
from frontend.utils.html import render_card_header, render_html


def render_model_monitoring_page(
    *,
    client: AirPulseAPIClient,
    source_type: str,
    tz_mode: str,
) -> None:
    """Render saved M7 monitoring reports and history strictly isolated per source_type."""
    mon_res = client.get_monitoring_latest(source_type=source_type)
    hist_res = client.get_monitoring_history(source_type=source_type, limit=15)

    st.info(
        f"Viewing isolated monitoring report for **{source_display_name(source_type)}** (`{source_type}`). "
        "Switch Source Classification in the left sidebar to inspect the other source independently."
    )

    if not mon_res.ok or not mon_res.data:
        render_empty_or_unavailable_card(
            title=f"Monitoring Report Unavailable ({source_type})",
            reason=mon_res.error_message or "No saved M7 monitoring snapshot found.",
            status_tag="insufficient_data",
            detail_lines=[
                "Generate reports from CLI: .\\venv\\Scripts\\python.exe scripts/run_monitoring.py --from-db --source-type all"
            ],
        )
        return

    rep = mon_res.data
    suff = rep.get("data_sufficiency") or {}
    dq = rep.get("data_quality") or {}
    dr = rep.get("drift") or {}
    ph = rep.get("prediction_health") or {}
    mh = rep.get("model_health") or {}

    # Top 5 monitoring category status cards
    c1, c2, c3, c4, c5 = st.columns(5, gap="small")
    cards = [
        (
            c1,
            "Data Sufficiency",
            suff.get("status"),
            f"{suff.get('observed_distinct_hours', 0)}h / {suff.get('required_hours', 72)}h · targets={suff.get('valid_target_rows', 0)}",
        ),
        (
            c2,
            "Data Quality",
            dq.get("status"),
            f"rows={dq.get('total_rows', 0)} · dups={dq.get('duplicate_row_count', 0)} · neg={dq.get('negative_pm25_count', 0)}",
        ),
        (
            c3,
            "Covariate Drift",
            dr.get("status"),
            f"ref={dr.get('reference_rows', 0)} · curr={dr.get('current_rows', 0)} · drifted={len(dr.get('drifted_features') or [])}",
        ),
        (
            c4,
            "Prediction Health",
            ph.get("status"),
            f"count={ph.get('prediction_count', 0)} · invalid={ph.get('invalid_count', 0)} · neg={ph.get('negative_count', 0)}",
        ),
        (
            c5,
            "Model Health",
            mh.get("status"),
            f"avail={mh.get('available_model_count', 0)} · eligible={mh.get('production_eligible_count', 0)}",
        ),
    ]
    for col_ctx, heading, st_key, sub in cards:
        with col_ctx:
            render_html(
                f"""
                <div class="ap-card" style="padding:13px 14px;">
                  <div style="font-size:0.78rem; color:{PALETTE["text_muted"]}; margin-bottom:6px;">
                    {escape(heading)}
                  </div>
                  <div style="margin-bottom:8px;">{status_pill_html(st_key)}</div>
                  <div style="font-size:0.75rem; color:{PALETTE["text_secondary"]};">{escape(sub)}</div>
                </div>
                """
            )

    st.caption(
        f"Snapshot timestamp: {format_timestamp(rep.get('monitoring_timestamp_utc'), tz_mode=tz_mode)} · "
        f"Accuracy evaluation status: `{rep.get('accuracy_evaluation_status')}` · "
        "Note: Covariate drift reflects input distribution shifts only and does NOT measure model accuracy degradation."
    )

    # Row: Drift PSI chart + Quality & Model Health details
    col_dr, col_mh = st.columns([1.25, 1.0], gap="medium")
    with col_dr:
        with st.container(border=True):
            render_card_header(
                "Feature Distribution Drift (PSI)",
                right_html=status_pill_html(dr.get("status")),
            )
            feat_reports = dr.get("feature_reports") or {}
            st.plotly_chart(
                build_drift_psi_bar_chart(
                    feat_reports,
                    psi_warning=float(dr.get("psi_warning_threshold", 0.1)),
                    psi_critical=float(dr.get("psi_critical_threshold", 0.25)),
                    height=260,
                ),
                use_container_width=True,
                config={"displayModeBar": False},
            )
            for w in dr.get("warnings") or []:
                st.caption(f"• {w}")

    with col_mh:
        render_html(
            f"""
            <div class="ap-card">
              <div class="ap-card-header">
                <span class="ap-card-title">Artifact & Prediction Diagnostics</span>
                {status_pill_html(mh.get("degradation_status"))}
              </div>
              <div style="font-size:0.82rem; color:{PALETTE["text_secondary"]}; line-height:1.55;">
                <div><strong>Freshness Age:</strong> {escape(format_metric_value(dq.get("freshness_age_hours"), unit="h", decimals=2))} (stale={dq.get("is_stale")})</div>
                <div><strong>Uncovered Zones:</strong> {escape(", ".join(dq.get("uncovered_zones") or []) or "none")}</div>
                <div><strong>Prediction Summary:</strong> count={ph.get("prediction_count", 0)},
                mean={escape(format_metric_value(ph.get("mean"), unit="ug/m3", decimals=2))},
                median={escape(format_metric_value(ph.get("median"), unit="ug/m3", decimals=2))}</div>
                <div><strong>Model Degradation Status:</strong> <code>{escape(str(mh.get("degradation_status")))}</code></div>
              </div>
            </div>
            """
        )
        model_rows = []
        for mname, minfo in sorted((mh.get("models") or {}).items()):
            val_m = minfo.get("validation_metrics") or {}
            test_m = minfo.get("test_metrics") or {}
            uncovered = minfo.get("uncovered_zones") or []
            model_rows.append(
                {
                    "Model": mname,
                    "Quality Status": minfo.get("quality_status") or minfo.get("status"),
                    "Prod Eligible": minfo.get("production_eligible"),
                    "Pilot Eligible": minfo.get("pilot_eligible", False),
                    "Val MAE": round(val_m["mae"], 3) if isinstance(val_m.get("mae"), (int, float)) else None,
                    "Val R2": round(val_m["r2"], 3) if isinstance(val_m.get("r2"), (int, float)) else None,
                    "Test MAE": round(test_m["mae"], 3) if isinstance(test_m.get("mae"), (int, float)) else None,
                    "Test R2": round(test_m["r2"], 3) if isinstance(test_m.get("r2"), (int, float)) else None,
                    "Uncovered Zones": ", ".join(uncovered) if uncovered else "none",
                    "Version": minfo.get("model_version") or "Not yet trained",
                    "Last Trained": format_timestamp(minfo.get("training_timestamp_utc"), tz_mode=tz_mode),
                }
            )
        if model_rows:
            st.dataframe(pd.DataFrame(model_rows), use_container_width=True, hide_index=True)

    # Zone monitoring table & Warnings/Recommendations
    zones_dict = rep.get("zones") or {}
    if zones_dict:
        with st.expander("Zone-Level Monitoring Breakdown (All 10 Zones)", expanded=True):
            z_rows = [
                {
                    "Zone": z["zone_name"],
                    "Rows": z["row_count"],
                    "Distinct Hours": z["distinct_hours"],
                    "Data Quality": z["data_quality_status"],
                    "Zone Drift": z["drift_status"],
                    "PM2.5 PSI": z["pm2_5_psi"] if z["pm2_5_psi"] is not None else "Insufficient",
                    "Predictions": z["prediction_count"],
                }
                for z in sorted(zones_dict.values(), key=lambda x: x["zone_name"])
            ]
            st.dataframe(pd.DataFrame(z_rows), use_container_width=True, hide_index=True)

    col_w, col_h = st.columns(2, gap="medium")
    with col_w:
        st.markdown("**Warnings & Recommendations**")
        for msg in rep.get("warnings") or []:
            st.warning(msg)
        for rec in rep.get("recommendations") or []:
            st.info(rec)
    with col_h:
        st.markdown(f"**Saved Report History ({source_type})**")
        hist_reports = ((hist_res.data or {}).get("reports") or []) if hist_res.ok else []
        if not hist_reports:
            st.caption("No historical monitoring snapshots found.")
        else:
            st.dataframe(
                pd.DataFrame(hist_reports)[
                    [
                        "monitoring_timestamp_utc",
                        "overall_status",
                        "data_sufficiency_status",
                        "data_quality_status",
                        "drift_status",
                        "warning_count",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )
