"""Page 3: 3-Hour PM2.5 Forecasting interface wired to FastAPI M5/M8 endpoints."""

from html import escape
import json

import streamlit as st

from frontend.components.status import render_empty_or_unavailable_card, status_pill_html
from frontend.services.api_client import AirPulseAPIClient
from frontend.styles.theme import PALETTE
from frontend.utils.formatters import format_metric_value, format_timestamp, source_display_name
from frontend.utils.html import render_card_header, render_html


def render_forecasting_page(
    *,
    client: AirPulseAPIClient,
    source_type: str,
    tz_mode: str,
) -> None:
    """Render interactive 3-hour PM2.5 forecasting page with honest unavailable states."""
    zones_res = client.get_zones()
    models_res = client.get_models(source_type=source_type)
    mon_res = client.get_monitoring_latest(source_type=source_type)

    if not zones_res.ok or not zones_res.data:
        render_empty_or_unavailable_card(
            title="Forecasting Configuration Unavailable",
            reason=zones_res.error_message or "Unable to fetch zones from FastAPI backend.",
            status_tag="unavailable",
        )
        return

    zones = zones_res.data.get("zones") or []
    zone_map = {z["zone_id"]: z["name"] for z in zones}
    models_data = models_res.data if models_res.ok and models_res.data else {}
    models_dict = models_data.get("models") or {}

    suff = ((mon_res.data or {}).get("data_sufficiency") or {}) if mon_res.ok and mon_res.data else {}
    obs_hrs = suff.get("observed_distinct_hours")
    req_hrs = suff.get("required_hours", 72)

    col_left, col_right = st.columns([1.05, 1.4], gap="medium")

    with col_left:
        with st.container(border=True):
            render_card_header(
                "Forecast Request Parameters",
                meta="Horizon fixed at +3 hours",
            )
            zone_choice = st.selectbox(
                "Target Bengaluru Zone",
                options=list(zone_map.keys()),
                format_func=lambda zid: f"{zone_map[zid]} ({zid})",
            )
            st.text_input(
                "Isolated Source Classification",
                value=source_display_name(source_type),
                disabled=True,
            )
            model_choice = st.selectbox(
                "Model Estimator",
                options=["random_forest", "linear_regression", "persistence"],
            )

            input_mode = st.radio(
                "Feature Source",
                options=["Latest Gold DB Features (GET)", "Custom Feature Payload (POST)"],
                horizontal=False,
            )

            custom_features = None
            if input_mode == "Custom Feature Payload (POST)":
                raw_json = st.text_area(
                    "Features JSON",
                    value=json.dumps(
                        {
                            "timestamp_utc": "2026-12-10T12:00:00Z",
                            "pm2_5_current": 45.0,
                            "temperature_2m": 25.0,
                            "relative_humidity_2m": 58.0,
                            "wind_speed_10m": 3.2,
                        },
                        indent=2,
                    ),
                    height=145,
                )
                try:
                    custom_features = json.loads(raw_json)
                except json.JSONDecodeError as exc:
                    st.error(f"Invalid JSON payload: {exc}")

            run_btn = st.button("Generate +3h PM2.5 Forecast", type="primary", use_container_width=True)

        # Model Inventory Readiness summary for active source_type
        render_html(
            f"""
            <div class="ap-card">
              <div class="ap-card-header">
                <span class="ap-card-title">Saved Artifacts — {escape(source_type)}</span>
                {status_pill_html(models_data.get("status", "no_artifacts"))}
              </div>
              <div style="font-size:0.82rem; color:{PALETTE["text_secondary"]};">
                Available artifacts: <strong>{models_data.get("available_model_count", 0)}</strong> ·
                Production-eligible: <strong>{models_data.get("production_eligible_count", 0)}</strong>
              </div>
              <div style="font-size:0.78rem; color:{PALETTE["text_muted"]}; margin-top:4px;">
                Data sufficiency: {escape(str(obs_hrs if obs_hrs is not None else '?'))}h / {escape(str(req_hrs))}h required
              </div>
            </div>
            """
        )

    with col_right:
        selected_info = models_dict.get(model_choice) or {}
        if selected_info:
            render_html(
                f"""
                <div class="ap-card">
                  <div class="ap-card-header">
                    <span class="ap-card-title">Model Details: {escape(model_choice)}</span>
                    {status_pill_html(selected_info.get("status"))}
                  </div>
                  <div style="font-size:0.82rem; color:{PALETTE["text_secondary"]}; line-height:1.6;">
                    <div>Artifact exists: <strong>{selected_info.get("artifact_exists")}</strong> ·
                    Loadable: <strong>{selected_info.get("load_succeeded")}</strong> ·
                    Production eligible: <strong>{selected_info.get("production_eligible")}</strong></div>
                    <div>Model version: <code>{escape(str(selected_info.get("model_version") or "none"))}</code></div>
                  </div>
                </div>
                """
            )

        if run_btn:
            if input_mode == "Latest Gold DB Features (GET)":
                f_res = client.get_zone_forecast(
                    zone_id=zone_choice,
                    source_type=source_type,
                    model_name=model_choice,
                )
            elif custom_features is not None:
                f_res = client.post_forecast(
                    zone_id=zone_choice,
                    source_type=source_type,
                    model_name=model_choice,
                    features=custom_features,
                )
            else:
                f_res = None

            if f_res is not None:
                if f_res.ok and f_res.data:
                    pred = f_res.data
                    pred_val = format_metric_value(
                        pred.get("predicted_pm2_5"),
                        unit=pred.get("unit", "ug/m3"),
                        decimals=2,
                    )
                    prod_pill = status_pill_html(
                        "completed" if pred.get("production_eligible") else "unvalidated_artifact"
                    )
                    render_html(
                        f"""
                        <div class="ap-card">
                          <div class="ap-card-header">
                            <span class="ap-card-title">3-Hour PM2.5 Forecast Result</span>
                            {prod_pill}
                          </div>
                          <div class="ap-hero-number" style="margin:8px 0;">{escape(pred_val)}</div>
                          <div style="font-size:0.84rem; color:{PALETTE["text_secondary"]}; line-height:1.6;">
                            <div><strong>Zone:</strong> {escape(zone_map.get(pred['zone_id'], pred['zone_id']))}</div>
                            <div><strong>Source Type:</strong> {escape(pred['source_type'])}</div>
                            <div><strong>Origin Time:</strong> {escape(format_timestamp(pred.get('origin_timestamp_utc'), tz_mode=tz_mode))}</div>
                            <div><strong>Forecast For (+{pred['horizon_hours']}h):</strong> {escape(format_timestamp(pred.get('prediction_timestamp_utc'), tz_mode=tz_mode))}</div>
                            <div><strong>Model & Version:</strong> {escape(pred['model_name'])} (<code>{escape(pred['model_version'])}</code>)</div>
                            <div><strong>Feature Source:</strong> {escape(pred['feature_source'])}</div>
                          </div>
                        </div>
                        """
                    )
                    for w in pred.get("warnings") or []:
                        st.warning(w)
                else:
                    render_empty_or_unavailable_card(
                        title="Model Unavailable / Insufficient Training Data",
                        reason=f_res.error_message or "Forecast request could not be completed.",
                        status_tag="insufficient_data"
                        if f_res.status_code in (404, 503)
                        else "unavailable",
                        detail_lines=[
                            f"Error code: {f_res.error_code} (HTTP {f_res.status_code})",
                            f"Current observed history ({source_type}): {obs_hrs if obs_hrs is not None else 'not evaluated'}h / {req_hrs}h sufficiency threshold.",
                            "No synthetic or fallback forecast was substituted.",
                        ],
                    )
        else:
            render_empty_or_unavailable_card(
                title="Forecast Standby",
                reason=(
                    "Select a zone, isolated source classification, and estimator, then click "
                    "'Generate +3h PM2.5 Forecast'. If no trained model exists yet (< 72h data), "
                    "the dashboard reports the exact backend reason without inventing numbers."
                ),
                status_tag="no_artifacts" if models_data.get("available_model_count", 0) == 0 else "healthy",
                detail_lines=[
                    f"Data sufficiency ({source_type}): {obs_hrs if obs_hrs is not None else '?'}h / {req_hrs}h",
                    f"Saved artifacts: {models_data.get('available_model_count', 0)} | Production eligible: {models_data.get('production_eligible_count', 0)}",
                ],
            )
