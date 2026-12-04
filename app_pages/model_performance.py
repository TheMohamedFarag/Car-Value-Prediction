"""Model performance: accuracy, benchmark and where the model fails."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.main import ui
from src.main.dashboard import get_json, get_metadata, get_table, money, plain

NAMES = {"xgboost": "XGBoost", "lightgbm": "LightGBM", "catboost": "CatBoost",
         "hist_gbm": "HistGradientBoosting", "random_forest": "Random Forest",
         "ridge": "Ridge", "linear": "Linear Regression", "lasso": "Lasso"}
# the model's many internal inputs, grouped into things a person recognises
FEATURE_GROUPS = {
    "Model name": ("te_make_model", "te_model_text", "te_base_model", "base_model",
                   "base_model_freq", "model_word_count") + tuple(f"model_{i}" for i in range(12)),
    "Mileage": ("mileage", "log_mileage", "miles_per_year", "mileage_ratio_to_year_avg",
                "is_mileage_placeholder"),
    "Model year and age": ("year", "car_age", "is_classic"),
    "Make": ("make", "make_freq", "make_type_freq"),
    "Fuel": ("fuel",),
    "Engine size": ("cylinders", "cylinders_num"),
    "Trim keywords": ("is_turbo_or_performance", "is_luxury_or_sport_trim",
                      "is_work_or_heavy_duty"),
    "Body type": ("type",),
    "Title status": ("title_status", "is_clean_title"),
    "Condition": ("condition", "condition_score"),
    "Drive": ("drive",),
    "Transmission": ("transmission",),
}
SCENARIOS = {
    "standard_test_rows": ("Typical cars", "A random sample of 2,000 unseen cars"),
    "boundary_extreme_specs": ("Extreme values", "Very old or new cars, zero or huge mileage"),
    "unseen_categories": ("Unknown names", "Makes and values never seen in training"),
    "missing_values": ("Blank fields", "Each detail left empty in turn"),
    "malformed_types": ("Wrong formats", "Text where a number is expected, negative numbers"),
    "missing_columns": ("Missing columns", "Only make and year supplied"),
    "empty_input_rejected": ("Empty input", "Must be refused with a clear message"),
    "batch_equals_single": ("Batch vs single", "Same price alone or inside a file"),
    "row_order_invariance": ("Row order", "Reversing the rows must not change prices"),
    "determinism": ("Repeatability", "The same input twice gives the same price"),
    "mileage_sanity_trend": ("Mileage direction", "10k miles is not cheaper than 200k miles"),
}

meta = get_metadata()
report, comparison = get_json("evaluation_json"), get_table("model_comparison")
robustness = get_table("robustness_csv")
t, cv, tr = meta["test_metrics"], meta["cv_metrics"], meta["train_metrics"]
chosen = NAMES.get(meta["model"], meta["model"])

st.caption("For the technical audience: how accurate the model is and where it is weak.")
with ui.kpis("model"):
    a, b, c, d = st.columns(4)
a.metric("Test R²", f"{t['r2']:.3f}", border=True,
         help="Share of the price differences between cars that the model explains, on cars it "
              "never saw. 1.0 would be perfect.")
b.metric("Test MAE", money(t["mae"]), border=True,
         help="Mean absolute error: the average gap between estimate and listed price.")
c.metric("Test RMSE", money(t["rmse"]), border=True,
         help="Like MAE but large misses count much more, so it is higher.")
d.metric("Median absolute error", money(t["median_ae"]), border=True,
         help="Half of the test cars were priced within this amount.")

with ui.card("splits"):
    st.subheader(":material/splitscreen: Accuracy by data split", anchor=False)
    st.dataframe(pd.DataFrame(
        {name: [f"{m['r2']:.3f}", money(m["mae"]), money(m["rmse"])]
         for name, m in (("Training", tr), ("Cross-validation", cv), ("Held-out test", t))},
        index=["R²", "MAE", "RMSE"]), width="stretch",
        alt="Training, cross-validation and test metrics")
    st.caption(plain(
        f"{meta['rows']['train']:,} training rows, {meta['rows']['test']:,} test rows. Training "
        "scores are higher because the model has seen those cars; cross-validation and test are "
        "the honest figures. Price outliers were filtered before the split, so unusual listings "
        "are harder than this."))

if meta.get("monotone_constraints"):
    st.info(f"The final {chosen} model carries one price rule: **more miles can never raise "
            "the price**. Without it, a few cheap low-mileage adverts made some estimates rise "
            "with mileage. The rule costs a little accuracy.", icon=":material/rule:")

if comparison is not None:
    with ui.card("benchmark"):
        st.subheader(":material/leaderboard: Eight models compared (cross-validation)",
                     anchor=False)
        comparison = comparison.assign(
            Model=comparison["algorithm"].map(NAMES),
            Role=comparison["algorithm"].eq(meta["model"]).map({True: "Selected", False: "Other"}))
        st.altair_chart(
            alt.Chart(comparison).mark_bar(cornerRadiusEnd=4).encode(
                y=alt.Y("Model:N", sort="-x", title=None,
                        axis=alt.Axis(labelLimit=220, labelOverlap=False)),
                x=alt.X("r2_mean:Q", title="Cross-validation R²", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("Role:N", sort=["Selected", "Other"], title=None,
                                legend=alt.Legend(orient="top")),
                tooltip=["Model:N", alt.Tooltip("r2_mean:Q", title="CV R²", format=".4f"),
                         alt.Tooltip("mae_mean:Q", title="CV MAE", format="$,.0f")]
            ).properties(height=360, background="transparent"),
            width="stretch", alt=f"{chosen} has the highest cross-validation R²")
        st.dataframe(
            comparison[["Model", "r2_mean", "mae_mean", "rmse_mean", "train_r2_mean",
                        "latency_1_ms", "model_size_mb"]],
            hide_index=True, width="stretch", alt="Metrics, speed and size of each model",
            column_config={
                "r2_mean": st.column_config.NumberColumn("CV R²", format="%.4f"),
                "mae_mean": st.column_config.NumberColumn("CV MAE ($)", format="%.0f"),
                "rmse_mean": st.column_config.NumberColumn("CV RMSE ($)", format="%.0f"),
                "train_r2_mean": st.column_config.NumberColumn("Train R²", format="%.3f"),
                "latency_1_ms": st.column_config.NumberColumn(
                    "1 car (ms)", format="%.0f", help="Time to price one car."),
                "model_size_mb": st.column_config.NumberColumn("Size (MB)", format="%.1f")})
        best = comparison.set_index("algorithm").loc[meta["model"]]
        st.caption(f"All eight were compared fairly, without price rules ({chosen}: CV R² "
                   f"{best['r2_mean']:.3f}). The final model adds the mileage rule: CV R² "
                   f"{cv['r2']:.3f}.")

if report is not None:
    with ui.card("weak"):
        st.subheader(":material/troubleshoot: Where the model is weak", anchor=False)
        bands = pd.DataFrame(report["by_price_band"])
        order = list(bands["price_band"])
        bands["Direction"] = bands["bias"].gt(0).map({True: "Estimates too high",
                                                      False: "Estimates too low"})
        left, right = st.columns(2)
        with left:
            st.altair_chart(
                alt.Chart(bands).mark_bar(cornerRadiusEnd=4).encode(
                    x=alt.X("price_band:N", sort=order, title="Actual price"),
                    y=alt.Y("median_pct_error:Q", title="Typical error (%)"),
                    tooltip=[alt.Tooltip("price_band:N", title="Actual price"),
                             alt.Tooltip("n:Q", title="Test cars", format=","),
                             alt.Tooltip("mae:Q", title="MAE", format="$,.0f")]
                ).properties(height=320, background="transparent"),
                width="stretch", alt="Percentage error is largest for cars under $5,000")
            st.caption("Cheap cars have the largest percentage error: a few hundred dollars is a "
                       "big share of their price.")
        with right:
            st.altair_chart(
                alt.Chart(bands).mark_bar(cornerRadiusEnd=4).encode(
                    x=alt.X("price_band:N", sort=order, title="Actual price"),
                    y=alt.Y("bias:Q", title="Average estimate minus price",
                            axis=alt.Axis(format="$,.0f")),
                    color=alt.Color("Direction:N", title=None, legend=alt.Legend(orient="top")),
                    tooltip=[alt.Tooltip("price_band:N", title="Actual price"),
                             alt.Tooltip("bias:Q", title="Average difference", format="$,.0f")]
                ).properties(height=320, background="transparent"),
                width="stretch",
                alt="Cheap cars are over-estimated and expensive cars under-estimated")
            st.caption("The model pulls toward the middle: cheap cars come out a little high, "
                       "expensive cars low.")

    imp = report.get("feature_importance")
    if imp:
        with ui.card("reliance"):
            st.subheader(":material/account_tree: What the model relies on", anchor=False)
            lookup = {name: group for group, names in FEATURE_GROUPS.items() for name in names}
            frame = (pd.DataFrame({"group": [lookup.get(k, "Other details") for k in imp],
                                   "share": list(imp.values())})
                     .groupby("group", as_index=False)["share"].sum())
            frame["share"] /= frame["share"].sum()
            st.altair_chart(
                alt.Chart(frame).mark_bar(cornerRadiusEnd=4).encode(
                    y=alt.Y("group:N", sort="-x", title=None,
                            axis=alt.Axis(labelLimit=220, labelOverlap=False)),
                    x=alt.X("share:Q", title="Share of importance", axis=alt.Axis(format="%")),
                    tooltip=[alt.Tooltip("group:N", title="Detail"),
                             alt.Tooltip("share:Q", title="Share", format=".1%")]
                ).properties(height=max(240, 30 * len(frame)), background="transparent"),
                width="stretch", alt="Model name, mileage and age matter most")
            st.caption("How much the model's decisions use each detail (XGBoost gain, among its 20 "
                       "most important inputs). It shows reliance, not cause.")

if robustness is not None:
    with ui.card("robust"):
        st.subheader(":material/health_and_safety: Robustness checks", anchor=False)
        table = pd.DataFrame({
            "Check": [SCENARIOS.get(s, (s, ""))[0] for s in robustness["scenario"]],
            "What it tries": [SCENARIOS.get(s, ("", ""))[1] for s in robustness["scenario"]],
            "Passed": robustness["passed"].astype(bool),
            "Cars": robustness["n_rows"],
            "Result": robustness["detail"].str.replace("R2=", "R²=", regex=False),
        })
        st.dataframe(table, hide_index=True, width="stretch", height="content",
                     alt="Input scenarios and whether each passed",
                     column_config={"Passed": st.column_config.CheckboxColumn(disabled=True)})
        st.caption(f"{int(table['Passed'].sum())} of {len(table)} passed. The R² for typical cars "
                   "comes from a 2,000-car sample, so it differs from the full test R² above.")
