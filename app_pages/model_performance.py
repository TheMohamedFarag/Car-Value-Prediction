"""Model performance: accuracy, benchmark and where the model fails."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.main.dashboard import get_json, get_metadata, get_table, money

NAMES = {"xgboost": "XGBoost", "lightgbm": "LightGBM", "catboost": "CatBoost",
         "hist_gbm": "HistGradientBoosting", "random_forest": "Random Forest",
         "ridge": "Ridge", "linear": "Linear Regression", "lasso": "Lasso"}

meta = get_metadata()
report, comparison = get_json("evaluation_json"), get_table("model_comparison")
robustness = get_table("robustness_csv")
t, cv, tr = meta["test_metrics"], meta["cv_metrics"], meta["train_metrics"]

st.caption("For the technical audience: how accurate the model is and where it is weak.")
a, b, c, d = st.columns(4)
a.metric("Test R²", f"{t['r2']:.3f}", border=True)
b.metric("Test MAE", money(t["mae"]), border=True)
c.metric("Test RMSE", money(t["rmse"]), border=True)
d.metric("Median absolute error", money(t["median_ae"]), border=True)

st.subheader("Accuracy by data split", anchor=False)
st.dataframe(pd.DataFrame(
    {name: [f"{m['r2']:.3f}", money(m["mae"]), money(m["rmse"])]
     for name, m in (("Training", tr), ("Cross-validation", cv), ("Held-out test", t))},
    index=["R²", "MAE", "RMSE"]), width="stretch",
    alt="Training, cross-validation and test metrics")
st.caption(f"{meta['rows']['train']:,} training rows, {meta['rows']['test']:,} test rows. Price "
           "outliers were filtered before the split, so unusual listings are harder than this.")

if comparison is not None:
    st.subheader("Eight models compared (cross-validation)", anchor=False)
    comparison = comparison.assign(Model=comparison["algorithm"].map(NAMES))
    st.altair_chart(
        alt.Chart(comparison).mark_bar().encode(
            y=alt.Y("Model:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
            x=alt.X("r2_mean:Q", title="Cross-validation R²", scale=alt.Scale(domain=[0, 1])),
            color=alt.condition(alt.datum.algorithm == meta["model"],
                                alt.value("#047954"), alt.value("#9BB8D3")),
            tooltip=["Model:N", alt.Tooltip("r2_mean:Q", format=".4f"),
                     alt.Tooltip("mae_mean:Q", format=",.0f")]),
        width="stretch", alt="XGBoost has the highest cross-validation R²")
    st.dataframe(
        comparison[["Model", "r2_mean", "mae_mean", "rmse_mean", "train_r2_mean",
                    "latency_1_ms", "model_size_mb"]],
        hide_index=True, width="stretch", alt="Metrics, speed and size of each model",
        column_config={
            "r2_mean": st.column_config.NumberColumn("CV R²", format="%.4f"),
            "mae_mean": st.column_config.NumberColumn("CV MAE ($)", format="%.0f"),
            "rmse_mean": st.column_config.NumberColumn("CV RMSE ($)", format="%.0f"),
            "train_r2_mean": st.column_config.NumberColumn("Train R²", format="%.3f"),
            "latency_1_ms": st.column_config.NumberColumn("1 car (ms)", format="%.0f"),
            "model_size_mb": st.column_config.NumberColumn("Size (MB)", format="%.1f")})

if report is not None:
    st.subheader("Where the model is weak", anchor=False)
    bands = pd.DataFrame(report["by_price_band"])
    left, right = st.columns(2)
    with left:
        st.altair_chart(
            alt.Chart(bands).mark_bar(color="#336EA8").encode(
                x=alt.X("price_band:N", sort=list(bands["price_band"]), title="Actual price"),
                y=alt.Y("median_pct_error:Q", title="Median error (%)"),
                tooltip=["price_band:N", "n:Q", "mae:Q"]),
            width="stretch", alt="Percentage error is largest for cars under $5,000")
    with right:
        st.altair_chart(
            alt.Chart(bands).mark_bar().encode(
                x=alt.X("price_band:N", sort=list(bands["price_band"]), title="Actual price"),
                y=alt.Y("bias:Q", title="Average over (+) or under (-) estimate ($)"),
                color=alt.condition(alt.datum.bias > 0, alt.value("#D7B119"),
                                    alt.value("#047954"))),
            width="stretch", alt="Cheap cars are over-estimated and expensive cars under-estimated")
    imp = report.get("feature_importance")
    if imp:
        st.subheader("What the model relies on", anchor=False)
        frame = pd.DataFrame({"feature": list(imp), "importance": list(imp.values())}).head(12)
        st.altair_chart(
            alt.Chart(frame).mark_bar(color="#047954").encode(
                y=alt.Y("feature:N", sort="-x", title=None),
                x=alt.X("importance:Q", title="Importance")),
            width="stretch", alt="Model name, year and age matter most")

if robustness is not None:
    st.subheader("Robustness checks", anchor=False)
    st.dataframe(robustness, hide_index=True, width="stretch",
                 alt="Input scenarios and whether each passed")
