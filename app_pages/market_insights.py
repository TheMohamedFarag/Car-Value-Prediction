"""Market insights: how prices move in the listing data."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.main.dashboard import get_json, money

GREEN, BLUE, GOLD = "#047954", "#336EA8", "#D7B119"

summary = get_json("market_summary")
if summary is None:
    st.info("Run `python run.py evaluate` to build the market summary.")
    st.stop()

st.caption("For buyers, sellers and dealers: what used cars were listed for in the training data.")
a, b, c, d = st.columns(4)
a.metric("Listings analysed", f"{summary['listings']:,}", border=True)
b.metric("Median price", money(summary["median_price"]), border=True)
c.metric("Median mileage", f"{summary['median_mileage']:,.0f} mi", border=True)
d.metric("Median model year", str(summary["median_year"]), border=True)


def bars(rows: list, x: str, y: str, x_title: str, y_title: str, color: str,
         description: str, sort: list | str | None = None) -> None:
    """One Altair bar chart."""
    chart = alt.Chart(pd.DataFrame(rows)).mark_bar(color=color).encode(
        x=alt.X(f"{x}:N", sort=sort, title=x_title),
        y=alt.Y(f"{y}:Q", title=y_title),
        tooltip=[alt.Tooltip(f"{x}:N", title=x_title),
                 alt.Tooltip(f"{y}:Q", title=y_title, format=",.0f")])
    st.altair_chart(chart, width="stretch", alt=description)


left, right = st.columns(2)
with left:
    st.subheader("How listings are priced", anchor=False)
    rows = summary["price_bands"]
    bars(rows, "band", "listings", "Price band", "Listings", BLUE,
         "Most listings are priced below $20,000", [r["band"] for r in rows])
with right:
    st.subheader("Mileage lowers value", anchor=False)
    rows = summary["mileage_bands"]
    bars(rows, "band", "median_price", "Mileage (miles)", "Median price ($)", GREEN,
         "Median price falls as mileage rises", [r["band"] for r in rows])

st.subheader("Price by model year", anchor=False)
makes = ["All makes"] + sorted(summary["by_make_year"])
choice = st.selectbox("Make", makes)
years = summary["by_year"] if choice == "All makes" else summary["by_make_year"][choice]
st.altair_chart(
    alt.Chart(pd.DataFrame(years)).mark_line(point=True, color=GREEN).encode(
        x=alt.X("year:O", title="Model year"),
        y=alt.Y("median_price:Q", title="Median price ($)"),
        tooltip=["year:O", alt.Tooltip("median_price:Q", format=",.0f"), "listings:Q"]),
    width="stretch", alt="Newer model years are listed for more")

left, right = st.columns(2)
with left:
    st.subheader("Median price by make (15 most listed)", anchor=False)
    bars(summary["by_make"], "make", "median_price", "Make", "Median price ($)", BLUE,
         "Median listing price for the most common makes", "-y")
with right:
    st.subheader("Median price by body type", anchor=False)
    bars(summary["by_type"], "type", "median_price", "Body type", "Median price ($)", GOLD,
         "Pickups and trucks are listed highest", "-y")

st.subheader("Condition matters", anchor=False)
bars(summary["by_condition"], "condition", "median_price", "Condition", "Median price ($)",
     GREEN, "Better stated condition is listed for more", "-y")
st.caption("Listing (asking) prices, not confirmed sale prices.")
