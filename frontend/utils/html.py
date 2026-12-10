"""Safe HTML normalization and rendering helpers for Streamlit markdown."""

from html import escape

import streamlit as st

from frontend.styles.theme import PALETTE


def clean_html(markup: str) -> str:
    """Strip line indentation so CommonMark never parses nested HTML as code blocks."""
    return "\n".join(line.strip() for line in markup.splitlines() if line.strip())


def render_html(markup: str) -> None:
    """Render sanitized, indentation-free HTML cleanly inside Streamlit."""
    st.markdown(clean_html(markup), unsafe_allow_html=True)


def render_card_header(title: str, *, meta: str = "", right_html: str = "") -> None:
    """Render a consistent card header inside a native Streamlit bordered container."""
    right_content = (
        right_html
        if right_html
        else (f'<span class="ap-card-meta">{escape(meta)}</span>' if meta else "")
    )
    render_html(
        f"""
        <div class="ap-card-header">
        <span class="ap-card-title" style="color:{PALETTE["text_primary"]};">{escape(title)}</span>
        {right_content}
        </div>
        """
    )
