"""Car Value Prediction - Streamlit dashboard (Member 4).

Run from the repo root:  ``streamlit run streamlit_app.py``

Tabs:
  * Predict      - single car form -> price + plausible range + input warnings
  * Batch CSV    - upload a CSV of cars -> download predictions
  * Model report - metrics by data split, robustness results and diagnostic plots
"""
from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.conf.config import get_config, resolve_path
from src.main.predict import load_metadata, load_model, predict_price
from src.utils.logger import get_logger

log = get_logger("streamlit_app")
CFG = get_config()
st.set_page_config(page_title=CFG["app"]["title"], page_icon="🚗", layout="wide")


@st.cache_resource(show_spinner="Loading model…")
def get_model() -> Any:
    """Load the pipeline once per server process."""
    return load_model()


@st.cache_data
def get_metadata() -> dict[str, Any]:
    """Load model metadata (schema, metrics) once."""
    return load_metadata()


def money(x: float) -> str:
    """Format dollars."""
    return f"${x:,.0f}"


def single_prediction_tab(meta: dict[str, Any]) -> None:
    """Form for one car and its predicted price."""
    schema = meta["input_schema"]
    cats, nums = schema["categories"], schema["numeric"]
    lo_y, hi_y = CFG["data"]["valid_ranges"]["year"]

    def pick(col: str, default: str) -> str:
        opts = cats[col]
        return st.selectbox(col.replace("_", " ").title(), opts,
                            index=opts.index(default) if default in opts else 0)

    c1, c2, c3 = st.columns(3)
    with c1:
        make = pick("make", "toyota")
        known_models = schema["models_per_make"].get(make, [])
        model_choice = st.selectbox("Model (most common for this make)",
                                    known_models + ["other (type below)"])
        model_name = (st.text_input("Custom model name", "")
                      if model_choice == "other (type below)" else model_choice)
        year = st.slider("Year", int(max(lo_y, nums["year"]["min"])), int(hi_y),
                         int(nums["year"]["median"]))
    with c2:
        mileage = st.number_input("Mileage (miles)", min_value=0,
                                  max_value=int(CFG["data"]["valid_ranges"]["mileage"][1]),
                                  value=int(nums["mileage"]["median"]), step=1000)
        condition = pick("condition", "good")
        cylinders = pick("cylinders", "4 cylinders")
        fuel = pick("fuel", "gas")
    with c3:
        title_status = pick("title_status", "clean")
        transmission = pick("transmission", "automatic")
        drive = pick("drive", "fwd")
        car_type = pick("type", "sedan")

    if st.button("Estimate price", type="primary", width="stretch"):
        record = {"make": make, "model": model_name, "year": year, "mileage": mileage,
                  "condition": condition, "cylinders": cylinders, "fuel": fuel,
                  "title_status": title_status, "transmission": transmission,
                  "drive": drive, "type": car_type}
        res = predict_price(record, get_model(), meta)
        log.info("Single prediction %s -> %.0f", record, res.price[0])
        m1, m2, m3 = st.columns(3)
        m1.metric("Estimated price", money(res.price[0]))
        iv = meta["prediction_interval"]
        m2.metric(f"Low ({iv['low_q']:.0%} quantile)", money(res.low[0]))
        m3.metric(f"High ({iv['high_q']:.0%} quantile)", money(res.high[0]))
        st.caption(f"In validation, 80% of cars were listed between {iv['low_ratio']:.2f}x and "
                   f"{iv['high_ratio']:.2f}x of the predicted value.")
        for w in res.warnings:
            st.warning(w)


def batch_tab(meta: dict[str, Any]) -> None:
    """Upload a CSV and download predictions."""
    cols = CFG["data"]["input_columns"]
    st.write("Upload a CSV with these columns (missing ones are filled with defaults):")
    st.code(", ".join(cols))
    template = pd.DataFrame([{c: "" for c in cols}])
    st.download_button("Download empty template", template.to_csv(index=False),
                       "cars_template.csv", "text/csv")
    up = st.file_uploader("CSV file", type=["csv"])
    if up is None:
        return
    try:
        df = pd.read_csv(up)
    except Exception as exc:
        st.error(f"Could not read the CSV: {exc}")
        return
    limit = CFG["app"]["max_batch_rows"]
    if len(df) > limit:
        st.warning(f"Only the first {limit:,} rows are scored.")
        df = df.head(limit)
    try:
        res = predict_price(df, get_model(), meta)
    except ValueError as exc:
        st.error(str(exc))
        return
    out = res.to_frame()
    for w in res.warnings:
        st.warning(w)
    st.success(f"Scored {len(out):,} cars.")
    st.dataframe(out, width="stretch")
    st.download_button("Download predictions", out.to_csv(index=False),
                       "car_price_predictions.csv", "text/csv")


def report_tab(meta: dict[str, Any]) -> None:
    """Final model metrics, robustness results and diagnostic figures."""
    st.subheader(f"Model: {meta['model']} (the project's single production model)")
    t, cv = meta["test_metrics"], meta["cv_metrics"]
    st.markdown("#### Accuracy by data split")
    st.dataframe(pd.DataFrame(
        {"Training": [meta["train_metrics"][k] for k in ("r2", "mae", "rmse")],
         "Cross-validation (validation folds)": [cv[k] for k in ("r2", "mae", "rmse")],
         "Held-out test": [t[k] for k in ("r2", "mae", "rmse")]},
        index=["R²", "MAE ($)", "RMSE ($)"]).round(3), width="stretch")
    st.caption(f"{meta['rows']['train']:,} training rows, {meta['rows']['test']:,} test rows. "
               "The training data was filtered for price outliers before splitting, so "
               "unusual listings will be harder to price than these numbers suggest.")

    rob = resolve_path("robustness_csv")
    if rob.exists():
        st.markdown("#### Robustness checks")
        st.dataframe(pd.read_csv(rob), width="stretch")

    figs = sorted(resolve_path("figures_dir").glob("*.png"))
    if figs:
        st.markdown("#### Diagnostics")
        cols = st.columns(2)
        for i, f in enumerate(figs):
            cols[i % 2].image(str(f), caption=f.stem.replace("_", " "),
                              width="stretch")
    else:
        st.caption("Run `python -m src.main.evaluation` to generate diagnostic plots.")


def main() -> None:
    """Page entry point."""
    st.title("🚗 " + CFG["app"]["title"])
    try:
        meta = get_metadata()
        get_model()
    except FileNotFoundError as exc:
        st.error(f"{exc}")
        st.stop()
    st.caption(f"Model: **{meta['model']}** · test R² {meta['test_metrics']['r2']:.3f} · "
               f"MAE {money(meta['test_metrics']['mae'])}")
    tab1, tab2, tab3 = st.tabs(["Predict", "Batch CSV", "Model report"])
    with tab1:
        single_prediction_tab(meta)
    with tab2:
        batch_tab(meta)
    with tab3:
        report_tab(meta)


main()
