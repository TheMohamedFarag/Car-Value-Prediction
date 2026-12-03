"""Cached loaders and formatting shared by the Streamlit pages."""
from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.conf.config import resolve_path
from src.main.predict import load_metadata, load_model
from src.utils.io import load_json


@st.cache_resource(show_spinner="Loading model…")
def get_model() -> Any:
    """Load the pipeline once per server process."""
    return load_model()


@st.cache_data
def get_metadata() -> dict[str, Any]:
    """Model metadata: schema, metrics, price-range ratios."""
    return load_metadata()


@st.cache_data
def get_json(key: str) -> dict[str, Any] | None:
    """A JSON resource named in ``design.json`` -> ``paths``; ``None`` if absent."""
    path = resolve_path(key)
    return load_json(path) if path.exists() else None


@st.cache_data
def get_table(key: str) -> pd.DataFrame | None:
    """A CSV resource named in ``design.json`` -> ``paths``; ``None`` if absent."""
    path = resolve_path(key)
    return pd.read_csv(path) if path.exists() else None


def money(x: float) -> str:
    """Format dollars."""
    return f"${x:,.0f}"
