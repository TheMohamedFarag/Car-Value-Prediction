"""Price check: fair price, plausible range and a decision."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.conf.config import get_config
from src.main.dashboard import get_metadata, get_model, money
from src.main.predict import predict_price
from src.utils.logger import get_logger

log = get_logger("price_check")
CFG = get_config()
ADVICE = {"Good Deal": "The asking price is well below fair value. Buyer: act, after checking "
                       "the car and its title. Seller: you may be pricing too low.",
          "Fair Price": "The asking price is within 10% of fair value. Buyer: a small "
                        "negotiation at most. Seller: the price is competitive.",
          "Overpriced": "The asking price is well above fair value. Buyer: negotiate down "
                        "toward the estimate or walk away. Seller: expect slow interest."}

try:
    meta, model = get_metadata(), get_model()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()
schema = meta["input_schema"]
cats, nums = schema["categories"], schema["numeric"]
lo_y, hi_y = CFG["data"]["valid_ranges"]["year"]


def pick(col: str, default: str) -> str:
    """Select box over the categories seen in training."""
    opts = cats[col]
    return st.selectbox(col.replace("_", " ").capitalize(), opts,
                        index=opts.index(default) if default in opts else 0)


single, batch = st.tabs(["One car", "Many cars (CSV)"])
with single:
    c1, c2, c3 = st.columns(3)
    with c1:
        make = pick("make", "toyota")
        choice = st.selectbox("Model", schema["models_per_make"].get(make, [])
                              + ["other (type below)"])
        name = (st.text_input("Custom model name", "")
                if choice == "other (type below)" else choice)
        year = st.slider("Year", int(max(lo_y, nums["year"]["min"])), int(hi_y),
                         int(nums["year"]["median"]))
        asking = st.number_input("Asking price ($, optional)", min_value=0, value=None,
                                 step=500, placeholder="e.g. 12500")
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

    if st.button("Check price", type="primary", width="stretch"):
        record = {"make": make, "model": name, "year": year, "mileage": mileage,
                  "condition": condition, "cylinders": cylinders, "fuel": fuel,
                  "title_status": title_status, "transmission": transmission,
                  "drive": drive, "type": car_type}
        if asking:
            record[CFG["verdict"]["asking_column"]] = asking
        res = predict_price(record, model, meta)
        log.info("Price check %s -> %.0f", record, res.price[0])
        m1, m2, m3 = st.columns(3)
        m1.metric("Fair price estimate", money(res.price[0]), border=True)
        m2.metric("Likely low", money(res.low[0]), border=True)
        m3.metric("Likely high", money(res.high[0]), border=True)
        verdict = res.verdicts[0] if res.verdicts else None
        if verdict:
            diff = asking - res.price[0]
            show = {"Good Deal": st.success, "Fair Price": st.info,
                    "Overpriced": st.warning}[verdict]
            show(ADVICE[verdict], title=f"{verdict}: asking {money(asking)} is "
                 f"{money(abs(diff))} {'above' if diff > 0 else 'below'} the estimate")
        else:
            st.caption("Enter an asking price to get a Good Deal / Fair Price / Overpriced verdict.")
        for w in res.warnings:
            st.warning(w)

with batch:
    column = CFG["verdict"]["asking_column"]
    cols = CFG["data"]["input_columns"] + [column]
    st.write(f"Upload a CSV with these columns. `{column}` is optional and adds a verdict.")
    st.code(", ".join(cols))
    st.download_button("Download empty template",
                       pd.DataFrame([{c: "" for c in cols}]).to_csv(index=False),
                       "cars_template.csv", "text/csv")
    up = st.file_uploader("CSV file", type=["csv"])
    if up is not None:
        try:
            frame = pd.read_csv(up).head(CFG["app"]["max_batch_rows"])
            res = predict_price(frame, model, meta)
        except Exception as exc:
            st.error(f"Could not score the file: {exc}")
        else:
            out = res.to_frame()
            for w in res.warnings:
                st.warning(w)
            st.success(f"Scored {len(out):,} cars.")
            st.dataframe(out, width="stretch", alt="Predicted prices and verdicts")
            st.download_button("Download predictions", out.to_csv(index=False),
                               "car_price_predictions.csv", "text/csv")
