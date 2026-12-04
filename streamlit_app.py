"""Car Value Prediction - Streamlit dashboard.

Run from the repo root:  ``streamlit run streamlit_app.py``

Three pages (in ``app_pages/``):
  * Price check        - the model: fair price, range and a deal verdict
  * Market insights    - what the listings look like (buyers and dealers)
  * Model performance  - accuracy, benchmark and limits (technical readers)

The look (light and dark) is set in ``.streamlit/config.toml``; the banner,
cards and price meter are in ``src/main/ui.py``.
"""
from __future__ import annotations

import streamlit as st

from src.conf.config import get_config
from src.main import ui
from src.main.dashboard import get_metadata, money
from src.utils.logger import quiet_third_party_warnings

quiet_third_party_warnings()
TITLE = get_config()["app"]["title"]
BANNERS = {
    "Market insights": ("What are used cars listed for?",
                        "Prices by mileage, model year, make, body type and condition."),
    "Model performance": ("How far can you trust the estimate?",
                          "Accuracy on cars the model never saw, and where it is weak."),
    "Price check": ("What is this car really worth?",
                    "Describe it, add the asking price, and get a verdict."),
}

st.set_page_config(page_title=TITLE, page_icon=":material/directions_car:", layout="wide")

page = st.navigation(
    [
        st.Page("app_pages/market_insights.py", title="Market insights",
                icon=":material/bar_chart:", default=True,
                help="Prices in the listing data by year, mileage, make and condition."),
        st.Page("app_pages/model_performance.py", title="Model performance",
                icon=":material/monitoring:",
                help="Test accuracy, comparison of the eight models and error analysis."),
        st.Page("app_pages/price_check.py", title="Price check",
                icon=":material/sell:",
                help="Estimate a car's fair price and judge an asking price."),
    ],
    position="top",
)
ui.inject_style()
try:
    meta = get_metadata()
    chips = [(f"{meta['rows']['train']:,}", "listings learned from"),
             (f"{meta['test_metrics']['r2']:.3f}", "test R²"),
             (money(meta["test_metrics"]["median_ae"]), "median error")]
except FileNotFoundError:  # the page itself explains how to train the model
    chips = []
headline, text = BANNERS[page.title]
ui.hero(f"{TITLE}  ·  {page.title}", headline, text, chips)
page.run()
