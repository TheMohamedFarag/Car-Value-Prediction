"""Market insights: how prices move in the listing data."""
from __future__ import annotations

from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from src.main import ui
from src.main.dashboard import get_json, money
from src.main.labels import make_name, value_name

CONDITION_ORDER = ["salvage", "fair", "good", "excellent", "like new", "new"]
VAGUE = ("unknown", "other")  # not a real group: left out of the charts
DOLLARS = alt.Axis(format="$,.0f")

summary = get_json("market_summary")
if summary is None:
    st.info("Run `python run.py evaluate` to build the market summary.")
    st.stop()

st.caption("For buyers, sellers and dealers: what used cars were listed for in the training data.")
with ui.kpis("market"):
    a, b, c, d = st.columns(4)
a.metric("Listings analysed", f"{summary['listings']:,}", border=True,
         help="Cleaned listings used to train the model. Test listings are not counted here.")
b.metric("Median price", money(summary["median_price"]), border=True,
         help="Half of the listings asked less than this, half asked more.")
c.metric("Median mileage", f"{summary['median_mileage']:,.0f} mi", border=True,
         help="The middle odometer reading.")
d.metric("Median model year", str(summary["median_year"]), border=True,
         help="The middle model year.")


def bars(rows: list[dict[str, Any]], x: str, y: str, x_title: str, y_title: str,
         description: str, sort: list | str | None = None, dollars: bool = True) -> None:
    """One Altair bar chart in the theme's main colour."""
    chart = alt.Chart(pd.DataFrame(rows)).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X(f"{x}:N", sort=sort, title=x_title),
        y=alt.Y(f"{y}:Q", title=y_title, axis=DOLLARS if dollars else alt.Axis(format=",.0f")),
        tooltip=[alt.Tooltip(f"{x}:N", title=x_title),
                 alt.Tooltip(f"{y}:Q", title=y_title, format="$,.0f" if dollars else ",.0f"),
                 alt.Tooltip("listings:Q", title="Listings", format=",")]
    ).properties(height=320, background="transparent")
    st.altair_chart(chart, width="stretch", alt=description)


def named(rows: list[dict[str, Any]], key: str, name: Any) -> list[dict[str, Any]]:
    """Drop vague groups and give the rest readable names."""
    return [{**r, key: name(r[key])} for r in rows if r[key] not in VAGUE]


left, right = st.columns(2, gap="medium")
with left, ui.card("bands"):
    st.subheader(":material/payments: How listings are priced", anchor=False)
    rows = summary["price_bands"]
    bars(rows, "band", "listings", "Price band", "Listings",
         "Most listings are priced below $20,000", [r["band"] for r in rows], dollars=False)
with right, ui.card("mileage"):
    st.subheader(":material/speed: Mileage lowers value", anchor=False)
    rows = summary["mileage_bands"]
    bars(rows, "band", "median_price", "Mileage (miles)", "Median price",
         "Median price falls as mileage rises", [r["band"] for r in rows])

with ui.card("years"):
    st.subheader(":material/calendar_month: Price by model year", anchor=False)
    makes = ["all"] + sorted(m for m in summary["by_make_year"] if m not in VAGUE)
    choice = st.selectbox("Make", makes, help="The most listed brands.",
                          format_func=lambda m: "All makes" if m == "all" else make_name(m))
    years = summary["by_year"] if choice == "all" else summary["by_make_year"][choice]
    st.altair_chart(
        alt.Chart(pd.DataFrame(years)).mark_line(point=True).encode(
            x=alt.X("year:O", title="Model year"),
            y=alt.Y("median_price:Q", title="Median price", axis=DOLLARS),
            tooltip=[alt.Tooltip("year:O", title="Model year"),
                     alt.Tooltip("median_price:Q", title="Median price", format="$,.0f"),
                     alt.Tooltip("listings:Q", title="Listings", format=",")]
        ).properties(height=320, background="transparent"),
        width="stretch", alt="Newer model years are generally listed for more")
    st.caption("Very old cars can sit above middle-aged ones: the ones still for sale are often "
               "kept as classics. Years with few listings are left out.")

left, right = st.columns(2, gap="medium")
with left, ui.card("makes"):
    st.subheader(":material/factory: Median price by make", anchor=False)
    bars(named(summary["by_make"], "make", make_name), "make", "median_price", "Make",
         "Median price", "Median listing price for the most common makes", "-y")
    st.caption("The 15 most listed makes.")
with right, ui.card("types"):
    st.subheader(":material/directions_car: Median price by body type", anchor=False)
    bars(named(summary["by_type"], "type", lambda v: value_name("type", v)), "type",
         "median_price", "Body type", "Median price",
         "Pickups and trucks are listed highest", "-y")
    st.caption("'Truck' and 'Pickup' are separate labels that sellers chose. Listings with no "
               "body type, or 'other', are not shown.")

with ui.card("condition"):
    st.subheader(":material/verified: Condition matters", anchor=False)
    by_condition = {r["condition"]: r for r in summary["by_condition"]}
    ladder = [{**by_condition[c], "condition": value_name("condition", c)}
              for c in CONDITION_ORDER if c in by_condition]
    bars(ladder, "condition", "median_price", "Stated condition (worst to best)", "Median price",
         "Better stated condition is generally listed for more", [r["condition"] for r in ladder])
    silent = by_condition.get("unknown", {}).get("listings", 0) / summary["listings"]
    st.caption(f"Condition is what the seller wrote. 'Salvage' marks written-off cars, often newer "
               f"ones, so it can sit above 'Fair' (usually old cars). {silent:.0%} of listings state "
               "no condition and are not shown.")
st.caption("All prices are listing (asking) prices, not confirmed sale prices.")
