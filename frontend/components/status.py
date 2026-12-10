"""UI status indicators, pills, and honest unavailable-state panels."""

from html import escape

import streamlit as st

from frontend.styles.theme import PALETTE, status_label_and_color
from frontend.utils.html import render_html


def status_pill_html(raw_status: str | None, *, prefix: str = "") -> str:
    """Return subtle dark rounded status badge HTML."""
    label, color = status_label_and_color(raw_status)
    text = f"{prefix}{label}" if prefix else label
    return (
        f'<span class="ap-pill" style="color:{color};">'
        f'<span class="ap-dot" style="background-color:{color};"></span>'
        f"{escape(text)}</span>"
    )


def render_empty_or_unavailable_card(
    *,
    title: str,
    reason: str,
    status_tag: str = "insufficient_data",
    detail_lines: list[str] | None = None,
) -> None:
    """Render an intentional empty/unavailable card rather than fabricating metrics."""
    pill = status_pill_html(status_tag)
    details_html = ""
    if detail_lines:
        items = "".join(
            f'<li style="margin:4px 0; color:{PALETTE["text_secondary"]}; font-size:0.83rem;">'
            f"{escape(line)}</li>"
            for line in detail_lines
        )
        details_html = f'<ul style="margin:10px 0 0 18px; padding:0;">{items}</ul>'

    render_html(
        f"""
        <div class="ap-card">
          <div class="ap-card-header">
            <span class="ap-card-title">{escape(title)}</span>
            {pill}
          </div>
          <p style="margin:0; color:{PALETTE["text_secondary"]}; font-size:0.88rem; line-height:1.45;">
            {escape(reason)}
          </p>
          {details_html}
        </div>
        """
    )
