"""Price check: fair price, plausible range and a decision.

The dropdowns depend on each other: make -> model -> year -> body type -> fuel ->
cylinders -> drive -> transmission. Each one offers only what that model was
built with in that year, given the choices above it (see
``src/main/compatibility.py``).
"""
from __future__ import annotations

import io
from typing import Any

import pandas as pd
import streamlit as st

from src.conf.config import get_config
from src.main import ui
from src.main.compatibility import CASCADE, TITLES, load_compatibility
from src.main.dashboard import csv_safe, get_metadata, get_model, money, plain
from src.main.labels import make_name, model_name, model_names, value_name
from src.main.predict import predict_price
from src.utils.logger import get_logger

log = get_logger("price_check")
CFG = get_config()
OTHER_MODEL = "__other__"
LOW_ESTIMATE = 2500  # below this the typical percentage error is largest
VERDICT, QUANTILES = CFG["verdict"], CFG["evaluation"]["prediction_interval_quantiles"]
MARGIN = round((VERDICT["overpriced_above"] - 1) * 100)
COVERED = round((QUANTILES[1] - QUANTILES[0]) * 100)
ADVICE = {
    "Good Deal": "The asking price is well below fair value. Buyer: act, after checking the car "
                 "and its title. Seller: you may be pricing too low.",
    "Fair Price": f"The asking price is within {MARGIN}% of fair value. Buyer: a small "
                  "negotiation at most. Seller: the price is competitive.",
    "Overpriced": "The asking price is well above fair value. Buyer: negotiate down toward the "
                  "estimate or walk away. Seller: expect slow interest."}
HELP = {
    "type": "Body styles this model was sold with in the chosen year.",
    "fuel": "Fuel types built for this model and year (US EPA data).",
    "cylinders": "Engine sizes built for this model, year and fuel. Electric cars have none.",
    "drive": "Which wheels are driven. All-wheel drive is grouped with 4WD, as in the listings.",
    "transmission": "Gearboxes offered. Sellers sometimes list CVT gearboxes as 'Other'.",
}

try:
    meta, model = get_metadata(), get_model()
except FileNotFoundError:
    log.exception("Model files are missing")
    st.error("The model has not been trained yet. Run `python -m src.main.model`.")
    st.stop()
compat = load_compatibility()
if compat is None:
    st.error("Run `python -m src.main.compatibility` to build the table of valid combinations.")
    st.stop()
schema = meta["input_schema"]
notes: list[str] = []


def dependent(label: str, options: list, key: str, fmt: Any, help_text: str) -> Any:
    """Select box whose current choice is replaced if it no longer fits the car."""
    if key in st.session_state and st.session_state[key] not in options:
        old = st.session_state[key]
        st.session_state[key] = options[0]
        notes.append(f"{label}: {fmt(old)} changed to {fmt(options[0])}")
    return st.selectbox(label, options, key=key, format_func=fmt, help=help_text)


def car_form() -> tuple[dict[str, Any], float | None]:
    """The input widgets; returns the car record and the optional asking price."""
    st.session_state.setdefault("pc_make", "toyota")
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1, ui.card("car"):
        ui.step(1, "Pick the car")
        make = dependent("Make", compat.makes(), "pc_make",
                         lambda k: make_name(compat.label(k)),
                         "Brands found in the used-car listings the model learned from.")
        keys = compat.models(make)
        names = model_names(compat.label(make), [compat.label(make, k) for k in keys])
        model_key = dependent(
            "Model", keys + [OTHER_MODEL], "pc_model",
            lambda k: "Other (type the name)" if k == OTHER_MODEL
            else names.get(compat.label(make, k), compat.label(make, k)),
            "Most listed first. Trim names appear separately because sellers listed them "
            "that way.")
        if model_key == OTHER_MODEL:
            typed = st.text_input("Model name", key="pc_custom", max_chars=40,
                                  placeholder="e.g. corolla cross")
            model_text = typed.strip() or "other"
            _, model_key = compat.keys(compat.label(make), model_text)
        else:
            model_text = compat.label(make, model_key)

        lo, hi = compat.year_range(make, model_key)
        if lo == hi:
            lo -= 1
        # the slider is rebuilt when its range changes, so remember the year ourselves
        wanted = st.session_state.get("pc_year_wanted", 2015)
        start = min(max(wanted, lo), hi)
        if start != wanted and "pc_year_wanted" in st.session_state:
            notes.append(f"Year: {wanted} changed to {start} (this model: {lo}-{hi})")
        year = st.slider("Year", lo, hi, value=start,
                         help="Model years this car is listed for and was built.")
        st.session_state["pc_year_wanted"] = year

    chosen: dict[str, str] = {}
    with c2, ui.card("spec"):
        ui.step(2, "Specification")
        for field in CASCADE:
            chosen[field] = dependent(
                TITLES[field], compat.options(make, model_key, chosen, field, year),
                f"pc_{field}", lambda v, f=field: value_name(f, v), HELP[field])
    with c3, ui.card("price"):
        ui.step(3, "Condition and price")
        conditions = schema["categories"]["condition"]
        condition = st.selectbox(
            "Condition", conditions, index=conditions.index("good"), key="pc_condition",
            format_func=lambda v: value_name("condition", v),
            help="What the seller states. Sellers use 'New' loosely for used cars, so it can "
                 "price a little below 'Like new'.")
        mileage = st.number_input("Mileage (miles)", min_value=0,
                                  max_value=int(CFG["data"]["valid_ranges"]["mileage"][1]),
                                  value=int(schema["numeric"]["mileage"]["median"]), step=1000,
                                  help="Odometer reading. More miles never raise the estimate.")
        titles = schema["categories"]["title_status"]
        title_status = st.selectbox("Title status", titles, index=titles.index("clean"),
                                    format_func=lambda v: value_name("title_status", v),
                                    help="Legal record of the car. 'Salvage' means an insurer "
                                         "once wrote it off.")
        asking = st.number_input("Asking price ($, optional)", min_value=0,
                                 max_value=10_000_000, value=None, step=500,
                                 placeholder="e.g. 12500",
                                 help=f"Add it to get a verdict: {MARGIN}% or more below the "
                                      f"estimate is a Good Deal, {MARGIN}% or more above is "
                                      "Overpriced.")
    record = {"make": compat.label(make), "model": model_text, "year": year, "mileage": mileage,
              "condition": condition, "title_status": title_status, **chosen}
    return record, asking


def show_result(record: dict[str, Any], asking: float | None) -> None:
    """Estimate, range and verdict for one car."""
    if asking:
        record = {**record, VERDICT["asking_column"]: asking}
    res = predict_price(record, model, meta)
    log.info("Price check %s -> %.0f", record, res.price[0])
    price = float(res.price[0])
    verdict = res.verdicts[0] if res.verdicts else None
    car = (f"{record['year']} {make_name(record['make'])} "
           f"{model_name(record['make'], record['model'])}  ·  {record['mileage']:,} miles")
    st.html(ui.result_html(car, price, float(res.low[0]), float(res.high[0]), asking or None,
                           verdict, VERDICT["good_deal_below"], VERDICT["overpriced_above"],
                           COVERED))
    if verdict:
        diff = asking - price
        alert = {"Good Deal": st.success, "Fair Price": st.info, "Overpriced": st.warning}
        alert[verdict](plain(ADVICE[verdict]), title=plain(
            f"{verdict}: asking {money(asking)} is {money(abs(diff))} "
            f"{'above' if diff > 0 else 'below'} the estimate"))
    else:
        st.caption("Enter an asking price to get a Good Deal / Fair Price / Overpriced verdict.")
    age = pd.Timestamp.now().year - record["year"]
    if age >= 5 and record["mileage"] < 20_000:
        st.info("Few listings have mileage this low for a car of this age, so treat the "
                "estimate with extra care.", icon=":material/info:")
    if price < LOW_ESTIMATE:
        st.info(plain(f"Estimates under {money(LOW_ESTIMATE)} are the least accurate: such cars "
                      "are often sold for parts or listed with placeholder prices."),
                icon=":material/info:")
    for text in res.warnings:
        st.warning(plain(text))


def read_upload(data: bytes) -> pd.DataFrame:
    """Parse an uploaded CSV (UTF-8, or Windows text as saved by Excel)."""
    limit = CFG["app"]["max_batch_rows"]
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252")
    frame = pd.read_csv(io.StringIO(text), nrows=limit + 1)
    frame.columns = [str(c).strip().lower().replace(" ", "_") for c in frame.columns]
    return frame


def batch_form() -> None:
    """Score many cars from a CSV file."""
    column = VERDICT["asking_column"]
    cols = CFG["data"]["input_columns"] + [column]
    limit = CFG["app"]["max_batch_rows"]
    st.write(f"Upload a comma-separated file. It needs at least `make` and `model`; `{column}` "
             "is optional and adds a verdict. Rows whose details do not go together are marked "
             "in the `consistency` column.")
    st.code(", ".join(cols), language=None)
    example = {"make": "toyota", "model": "camry", "year": 2015, "mileage": 90000,
               "condition": "good", "cylinders": "4 cylinders", "fuel": "gas",
               "title_status": "clean", "transmission": "automatic", "drive": "fwd",
               "type": "sedan", column: 12000}
    st.download_button("Download example file",
                       pd.DataFrame([example])[cols].to_csv(index=False), "cars_example.csv",
                       "text/csv", icon=":material/download:")
    up = st.file_uploader("CSV file", type=["csv"], help=f"Up to 5 MB and {limit:,} cars.")
    if up is None:
        return
    try:
        frame = read_upload(up.getvalue())
        missing = [c for c in ("make", "model") if c not in frame.columns]
        if missing:
            st.error(f"The file needs the columns {' and '.join(missing)}. Download the example "
                     "file to see the layout.")
            return
        if frame.empty:
            st.error("The file has column names but no cars.")
            return
        if len(frame) > limit:
            st.warning(f"Only the first {limit:,} cars were scored.")
            frame = frame.head(limit)
        res = predict_price(frame, model, meta)
    except Exception:  # details go to the log, never to the page
        log.exception("Could not score an uploaded file")
        st.error("That file could not be read as a table of cars. Check that it is a "
                 "comma-separated CSV with one car per row.")
        return
    out = res.to_frame()
    st.success(f"Scored {len(out):,} car{'' if len(out) == 1 else 's'}.")
    if res.warnings:
        with st.expander(f"Input notes ({len(res.warnings)})", icon=":material/info:"):
            for text in res.warnings:
                st.write(plain(text))
    dollars = st.column_config.NumberColumn(format="dollar")
    st.dataframe(out, width="stretch", alt="Predicted prices, verdicts and consistency",
                 column_config={c: dollars for c in
                                ("predicted_price", "price_low", "price_high", column,
                                 "difference")})
    st.download_button("Download predictions", csv_safe(out).to_csv(index=False),
                       "car_price_predictions.csv", "text/csv", icon=":material/download:")


single, batch = st.tabs([":material/directions_car: One car",
                         ":material/table_view: Many cars (CSV)"])
with single:
    st.caption("Each list only offers what the model was built with in that year, given the "
               "choices above it (US EPA fuel economy data and the listings).")
    record, asking = car_form()
    if notes:
        st.info("\n".join(f"- {plain(n)}" for n in notes), icon=":material/sync:",
                title="Adjusted to match your choice")
    issues = compat.check(record)
    if issues:
        st.error("\n".join(f"- {plain(i)}" for i in issues),
                 title="These details do not go together")
    if st.button("Check price", type="primary", width="stretch", disabled=bool(issues),
                 icon=":material/sell:", key="check_price"):
        show_result(record, asking)

with batch, ui.card("batch"):
    batch_form()
