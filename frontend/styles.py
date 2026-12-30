"""CSS styling loader and UI badge helpers."""

from __future__ import annotations

import base64
from html import escape
from pathlib import Path

import streamlit as st

_ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"


def inject_custom_styles() -> None:
    """Load custom CSS from assets/styles.css into the Streamlit page."""
    css_path = _ASSETS_DIR / "styles.css"
    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def get_logo_data_uri() -> str | None:
    """Return base64 data URI for assets/logo.svg if present."""
    logo_path = _ASSETS_DIR / "logo.svg"
    if not logo_path.exists():
        return None
    encoded = base64.b64encode(logo_path.read_bytes()).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def render_pill(label: str, variant: str = "info") -> str:
    """Build an escaped HTML status pill span."""
    safe_label = escape(label)
    safe_variant = variant if variant in {"info", "warn", "success", "error"} else "info"
    return f'<span class="status-pill pill-{safe_variant}">{safe_label}</span>'
