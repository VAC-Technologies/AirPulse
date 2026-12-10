"""Narrow vertical left navigation sidebar matching docs/ui-reference.png."""

import streamlit as st

from frontend.components.branding import render_sidebar_branding
from frontend.config import FrontendConfig, PAGE_ORDER, SOURCE_TYPE_LABELS
from frontend.styles.theme import PALETTE
from frontend.utils.html import render_html

_NAV_ICONS: dict[str, str] = {
    "overview": "▦",
    "zone_explorer": "⌖",
    "forecasting": "∿",
    "model_monitoring": "⛨",
    "data_coverage": "◫",
    "about": "ⓘ",
}


def render_sidebar(
    *,
    config: FrontendConfig,
    backend_online: bool,
) -> tuple[str, str, str, bool]:
    """Render sidebar branding, page navigation, source isolation toggle, and controls.

    Returns:
        Tuple of `(active_page_key, active_source_type, tz_mode, refresh_clicked)`.
    """
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "overview"
    if "active_source_type" not in st.session_state:
        st.session_state["active_source_type"] = "ground_observation"
    if "tz_mode" not in st.session_state:
        st.session_state["tz_mode"] = "IST"

    with st.sidebar:
        render_sidebar_branding(app_title=config.app_title)

        for page_key, page_label, _ in PAGE_ORDER:
            is_active = st.session_state["active_page"] == page_key
            icon = _NAV_ICONS.get(page_key, "•")
            if st.button(
                f"{icon}  {page_label}",
                key=f"nav_{page_key}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state["active_page"] = page_key
                st.rerun()

        render_html(
            f'<hr style="border:none; border-top:1px solid {PALETTE["border_subtle"]}; margin:6px 0 8px 0;">'
        )

        render_html(
            f'<div style="font-size:0.72rem; color:{PALETTE["text_muted"]}; '
            f'text-transform:uppercase; letter-spacing:0.05em; margin-bottom:2px;">'
            f"Data Source Isolation</div>"
        )
        source_options = list(SOURCE_TYPE_LABELS.keys())
        current_idx = (
            source_options.index(st.session_state["active_source_type"])
            if st.session_state["active_source_type"] in source_options
            else 0
        )
        chosen_source = st.radio(
            "Source Classification",
            options=source_options,
            index=current_idx,
            format_func=lambda key: SOURCE_TYPE_LABELS[key],
            label_visibility="collapsed",
        )
        st.session_state["active_source_type"] = chosen_source

        tz_choice = st.selectbox(
            "Display Timezone",
            options=["IST", "UTC"],
            index=0 if st.session_state["tz_mode"] == "IST" else 1,
        )
        st.session_state["tz_mode"] = tz_choice

        refresh_clicked = st.button("↻  Refresh Backend Data", use_container_width=True)

        conn_dot = PALETTE["status_healthy"] if backend_online else PALETTE["status_critical"]
        conn_text = "API Online" if backend_online else "API Offline"
        render_html(
            f"""
            <div style="margin-top:8px; padding:8px 10px; border-radius:10px;
                        background-color:{PALETTE["bg_card"]}; border:1px solid {PALETTE["border_subtle"]};">
              <div style="display:flex; align-items:center; gap:7px; font-size:0.78rem; font-weight:600;">
                <span class="ap-dot" style="background-color:{conn_dot};"></span>
                <span>{conn_text}</span>
              </div>
              <div style="font-size:0.7rem; color:{PALETTE["text_muted"]}; margin-top:4px; word-break:break-all;">
                {config.api_url}
              </div>
            </div>
            """
        )

    return (
        str(st.session_state["active_page"]),
        str(st.session_state["active_source_type"]),
        str(st.session_state["tz_mode"]),
        refresh_clicked,
    )
