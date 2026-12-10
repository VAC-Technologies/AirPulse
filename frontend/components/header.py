"""Top workspace header bar matching the dark reference design."""

from html import escape

import streamlit as st

from frontend.components.status import status_pill_html
from frontend.styles.theme import PALETTE
from frontend.utils.formatters import format_timestamp, source_display_name
from frontend.utils.html import render_html


def render_page_header(
    *,
    title: str,
    subtitle: str,
    backend_online: bool,
    backend_status: str,
    retrieved_at_utc: str | None,
    source_type: str | None = None,
    tz_mode: str = "IST",
) -> None:
    """Render header title, location context, live backend indicator, and retrieval time."""
    if not backend_online:
        conn_pill = status_pill_html("unavailable", prefix="Backend: ")
    elif backend_status == "healthy":
        conn_pill = status_pill_html("healthy", prefix="Backend: ")
    else:
        conn_pill = status_pill_html(backend_status, prefix="Backend: ")

    retrieved_label = format_timestamp(
        retrieved_at_utc,
        tz_mode=tz_mode,
        missing_label="Not fetched",
    )
    source_chip = ""
    if source_type is not None:
        accent = (
            PALETTE["accent_ground"]
            if source_type == "ground_observation"
            else PALETTE["accent_model"]
        )
        source_chip = (
            f'<span class="ap-pill" style="color:{accent}; margin-right:6px;">'
            f"{escape(source_display_name(source_type))}</span>"
        )

    render_html(
        f"""
        <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center;
                    gap:12px; margin-bottom:1.1rem; padding-bottom:0.25rem;">
          <div>
            <div style="font-size:1.38rem; font-weight:700; color:{PALETTE["text_primary"]};
                        letter-spacing:-0.02em; line-height:1.2;">
              {escape(title)}
            </div>
            <div style="font-size:0.84rem; color:{PALETTE["text_muted"]}; margin-top:3px;">
              {escape(subtitle)}
            </div>
          </div>
          <div style="display:flex; flex-wrap:wrap; align-items:center; gap:8px;">
            {source_chip}
            {conn_pill}
            <span class="ap-pill" style="color:{PALETTE["text_secondary"]};">
              Retrieved: {escape(retrieved_label)}
            </span>
          </div>
        </div>
        """
    )
