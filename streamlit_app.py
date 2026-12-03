"""Car Value Prediction - Streamlit dashboard.

Run from the repo root:  ``streamlit run streamlit_app.py``

Three pages (in ``app_pages/``):
  * Price check        - the model: fair price, range and a deal verdict
  * Market insights    - what the listings look like (buyers and dealers)
  * Model performance  - accuracy, benchmark and limits (technical readers)
"""
from __future__ import annotations

import streamlit as st

from src.conf.config import get_config

st.set_page_config(page_title=get_config()["app"]["title"],
                   page_icon=":material/directions_car:", layout="wide")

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
st.title(f"{page.title}", anchor=False)
page.run()
