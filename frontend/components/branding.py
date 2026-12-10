"""Official AirPulse sidebar logo and VAC Technologies footer branding components."""

import base64
from functools import lru_cache
from html import escape
from io import BytesIO
from pathlib import Path

from frontend.styles.theme import PALETTE
from frontend.utils.html import render_html

_BRANDING_DIR = Path(__file__).resolve().parent.parent / "assets" / "branding"
AIRPULSE_LOGO_PATH: Path = _BRANDING_DIR / "airpulse-logo.jpeg"
VAC_LOGO_PATH: Path = _BRANDING_DIR / "vac-technologies-logo.jpeg"
VAC_WEBSITE_URL: str = "https://vac-technologies-website-qwk4.vercel.app/"


@lru_cache(maxsize=8)
def load_logo_data_uri(asset_path_str: str) -> str | None:
    """Load an official branding JPEG as a base64 data URI, returning None if unavailable."""
    path = Path(asset_path_str)
    if not path.is_file():
        return None
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if not raw:
        return None
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


@lru_cache(maxsize=8)
def _extract_transparent_png_data_uri(
    asset_path_str: str,
    *,
    use_min_channel: bool,
    opaque_cutoff: int,
    transparent_cutoff: int,
) -> str | None:
    """Convert white/near-white background to alpha=0 PNG while preserving original RGB artwork."""
    path = Path(asset_path_str)
    if not path.is_file():
        return None
    try:
        from PIL import Image, ImageChops
    except ImportError:
        return load_logo_data_uri(asset_path_str)

    try:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            r_ch, g_ch, b_ch = rgb.split()
            matte_metric = (
                ImageChops.darker(ImageChops.darker(r_ch, g_ch), b_ch)
                if use_min_channel
                else rgb.convert("L")
            )
            span = max(1, transparent_cutoff - opaque_cutoff)
            alpha = matte_metric.point(
                lambda v: (
                    255
                    if v <= opaque_cutoff
                    else (0 if v >= transparent_cutoff else int((transparent_cutoff - v) * 255 / span))
                )
            )
            bbox = alpha.getbbox()
            if bbox is None:
                return load_logo_data_uri(asset_path_str)
            rgba = Image.merge("RGBA", (r_ch, g_ch, b_ch, alpha)).crop(bbox)
            buf = BytesIO()
            rgba.save(buf, format="PNG")
    except OSError:
        return None

    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def load_transparent_symbol_data_uri(asset_path_str: str) -> str | None:
    """Remove white/light background from a monochrome logo JPEG into transparent PNG."""
    return _extract_transparent_png_data_uri(
        asset_path_str,
        use_min_channel=False,
        opaque_cutoff=90,
        transparent_cutoff=215,
    )


def load_transparent_vac_logo_data_uri(asset_path_str: str) -> str | None:
    """Convert the VAC Technologies JPEG white background to transparent PNG preserving colors."""
    return _extract_transparent_png_data_uri(
        asset_path_str,
        use_min_channel=True,
        opaque_cutoff=95,
        transparent_cutoff=235,
    )


def render_sidebar_branding(
    *,
    app_title: str = "AirPulse",
    subtitle: str = "Bengaluru MLOps Platform",
    logo_path: Path = AIRPULSE_LOGO_PATH,
) -> None:
    """Display the transparent AirPulse emblem beside the title in the upper-left sidebar."""
    data_uri = load_transparent_symbol_data_uri(str(logo_path.resolve()))
    if data_uri:
        logo_block = (
            '<div class="ap-sidebar-icon">'
            f'<img src="{data_uri}" alt="AirPulse logo" class="ap-sidebar-logo-symbol" />'
            "</div>"
        )
    else:
        logo_block = '<div class="ap-brand-logo" aria-label="AirPulse logo">AP</div>'

    render_html(
        f"""
        <div class="ap-brand-wrap">
        {logo_block}
        <div class="ap-brand-text">
        <div class="ap-brand-title">{escape(app_title)}</div>
        <div class="ap-brand-sub">{escape(subtitle)}</div>
        </div>
        </div>
        """
    )


def render_footer_branding(
    *,
    logo_path: Path = VAC_LOGO_PATH,
) -> None:
    """Render subtle reusable 'Powered by VAC Technologies' footer across all pages."""
    data_uri = load_transparent_vac_logo_data_uri(str(logo_path.resolve()))
    if data_uri:
        logo_inner = (
            f'<img src="{data_uri}" alt="VAC Technologies" class="ap-footer-logo-img" />'
        )
    else:
        logo_inner = (
            f'<span style="font-weight:600; color:{PALETTE["text_primary"]}; '
            f'font-size:0.84rem;">VAC Technologies</span>'
        )

    clickable_logo = (
        f'<a href="{VAC_WEBSITE_URL}" target="_blank" rel="noopener noreferrer" '
        f'class="ap-footer-logo-link" aria-label="VAC Technologies">{logo_inner}</a>'
    )

    render_html(
        f"""
        <div class="ap-footer" role="contentinfo" aria-label="Powered by VAC Technologies">
        <div class="ap-footer-left">
        <span>AirPulse · Hyperlocal Air Quality & Microclimate Forecasting · Bengaluru</span>
        </div>
        <div class="ap-footer-right">
        <span class="ap-footer-powered">Powered by</span>
        {clickable_logo}
        </div>
        </div>
        """
    )
