"""Page 6: About AirPulse architecture, stack, sources, and honest limitations."""

import streamlit as st

from frontend.styles.theme import PALETTE
from frontend.utils.html import render_html


def render_about_page() -> None:
    """Render concise project overview, architecture, stack, and integrity disclosures."""
    render_html(
        f"""
        <div class="ap-card">
          <div class="ap-card-header">
            <span class="ap-card-title">AirPulse — Hyperlocal Air Quality & Microclimate Forecasting</span>
            <span class="ap-card-meta">Bengaluru, Karnataka, India</span>
          </div>
          <p style="color:{PALETTE["text_secondary"]}; font-size:0.9rem; line-height:1.55;">
            <em>"Predicting tomorrow's pollution risks, one neighbourhood at a time."</em><br><br>
            AirPulse is an automated Data Engineering and MLOps platform collecting air-quality and
            meteorological measurements across ten target Bengaluru neighbourhoods, transforming them
            through a Medallion lakehouse pipeline, and forecasting 3-hour-ahead PM2.5 concentrations.
          </p>
        </div>
        """
    )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        render_html(
            f"""
            <div class="ap-card">
              <div class="ap-card-header">
                <span class="ap-card-title">End-to-End Architecture</span>
              </div>
              <ol style="color:{PALETTE["text_secondary"]}; font-size:0.85rem; line-height:1.7; padding-left:18px; margin:0;">
                <li><strong>Automated Ingestion (M2):</strong> Scheduled OpenAQ v3 ground sensors + Open-Meteo weather & AQ polls with cross-process advisory locks and retry/429 backoff.</li>
                <li><strong>Bronze Layer:</strong> Immutable raw JSON envelopes organized by source, date, and zone.</li>
                <li><strong>Silver Layer (M3):</strong> UTC timestamp normalization, unit standardization, quarantine rejections, and idempotent upserts in SQLite / PostgreSQL.</li>
                <li><strong>Gold Layer & Features (M3–M4):</strong> Hourly zone-level aggregates and leakage-free 3h lag/rolling/weather feature pipelines.</li>
                <li><strong>Forecasting & MLflow (M5–M6):</strong> Persistence, Linear Regression, and Random Forest models with 3h embargo splits, versioned artifacts, and local MLflow tracking.</li>
                <li><strong>Monitoring, FastAPI & Streamlit (M7–M9):</strong> Quality checks, PSI covariate drift, FastAPI v1 endpoints, and this obsidian dark analytics dashboard.</li>
              </ol>
            </div>
            """
        )

    with c2:
        render_html(
            f"""
            <div class="ap-card">
              <div class="ap-card-header">
                <span class="ap-card-title">Data Sources & Repository Stack</span>
              </div>
              <ul style="color:{PALETTE["text_secondary"]}; font-size:0.85rem; line-height:1.65; padding-left:18px; margin:0;">
                <li><strong>OpenAQ v3:</strong> Ground monitoring station observations (<code>ground_observation</code>).</li>
                <li><strong>Open-Meteo Air Quality & Weather:</strong> Modelled hourly atmospheric & weather forecasts (<code>model_forecast</code>).</li>
                <li><strong>Backend & Storage:</strong> Python 3.10+, FastAPI, Uvicorn, SQLAlchemy 2.0, Alembic, SQLite / PostgreSQL, HTTPX, Pandas.</li>
                <li><strong>MLOps & UI:</strong> Scikit-learn, Joblib, MLflow, Streamlit, Plotly.</li>
              </ul>
              <div style="margin-top:14px; padding-top:10px; border-top:1px solid {PALETTE["border_subtle"]};
                          font-size:0.82rem; color:{PALETTE["text_muted"]};">
                <strong style="color:{PALETTE["text_primary"]};">Known Limitations & Integrity Guarantees:</strong><br>
                • Ground observations and model-generated data are never mixed.<br>
                • PM2.5 concentrations are shown in actual units (µg/m³), never mislabeled as CPCB AQI.<br>
                • Forecasting models require at least 72 hours (14–30 days recommended) before production validation; unavailable models are surfaced honestly.<br>
                • Zones without a nearby active OpenAQ PM2.5 station (e.g. Whitefield) explicitly report 0 ground hours.
              </div>
            </div>
            """
        )
