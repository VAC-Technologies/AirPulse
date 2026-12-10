"""Main Streamlit entrypoint for the AirPulse M9 hyperlocal forecasting dashboard."""

from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.components.branding import render_footer_branding  # noqa: E402
from frontend.components.header import render_page_header  # noqa: E402
from frontend.components.sidebar import render_sidebar  # noqa: E402
from frontend.config import PAGE_ORDER, get_frontend_config  # noqa: E402
from frontend.pages.about import render_about_page  # noqa: E402
from frontend.pages.data_coverage import render_data_coverage_page  # noqa: E402
from frontend.pages.forecasting import render_forecasting_page  # noqa: E402
from frontend.pages.model_monitoring import render_model_monitoring_page  # noqa: E402
from frontend.pages.overview import render_overview_page  # noqa: E402
from frontend.pages.zone_explorer import render_zone_explorer_page  # noqa: E402
from frontend.services.api_client import AirPulseAPIClient  # noqa: E402

_CSS_PATH = Path(__file__).resolve().parent / "styles" / "custom.css"

_PAGE_SUBTITLES: dict[str, str] = {
    "overview": "Bengaluru Air Quality, Weather Context & Pipeline Readiness",
    "zone_explorer": "Inspect Individual Bengaluru Neighbourhoods (Ground vs. Modelled Data Separated)",
    "forecasting": "3-Hour-Ahead PM2.5 Forecasting via FastAPI & Saved Model Artifacts",
    "model_monitoring": "Data Quality, PSI Covariate Drift, Prediction Validity & Model Health",
    "data_coverage": "Configured Zone Inventory & Source-Specific Hourly Coverage",
    "about": "System Architecture, Technology Stack & Data Integrity Principles",
}


def _inject_custom_css() -> None:
    if _CSS_PATH.exists():
        st.markdown(f"<style>{_CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def main() -> None:
    """Configure page theme, poll FastAPI health, and render selected AirPulse view."""
    config = get_frontend_config()
    st.set_page_config(
        page_title=f"{config.app_title} — Bengaluru Air Quality & Forecasting",
        page_icon="🌫",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()

    client = AirPulseAPIClient(config=config)
    health_res = client.get_health()
    backend_online = health_res.ok
    backend_status = (
        str((health_res.data or {}).get("status", "unknown"))
        if health_res.ok
        else "unavailable"
    )

    active_page, active_source_type, tz_mode, refresh_clicked = render_sidebar(
        config=config,
        backend_online=backend_online,
    )
    if refresh_clicked:
        st.rerun()

    page_titles = {key: label for key, label, _ in PAGE_ORDER}
    header_title = (
        f"AirPulse Dashboard — Bengaluru"
        if active_page == "overview"
        else f"AirPulse — {page_titles.get(active_page, active_page)}"
    )
    render_page_header(
        title=header_title,
        subtitle=_PAGE_SUBTITLES.get(active_page, config.tagline),
        backend_online=backend_online,
        backend_status=backend_status,
        retrieved_at_utc=health_res.retrieved_at_utc,
        source_type=active_source_type if active_page in ("overview", "forecasting", "model_monitoring") else None,
        tz_mode=tz_mode,
    )

    if active_page == "overview":
        render_overview_page(
            client=client,
            source_type=active_source_type,
            tz_mode=tz_mode,
            health_payload=health_res.data if health_res.ok else None,
        )
    elif active_page == "zone_explorer":
        render_zone_explorer_page(client=client, tz_mode=tz_mode)
    elif active_page == "forecasting":
        render_forecasting_page(client=client, source_type=active_source_type, tz_mode=tz_mode)
    elif active_page == "model_monitoring":
        render_model_monitoring_page(client=client, source_type=active_source_type, tz_mode=tz_mode)
    elif active_page == "data_coverage":
        render_data_coverage_page(client=client, tz_mode=tz_mode)
    else:
        render_about_page()

    render_footer_branding()


if __name__ == "__main__":
    main()
