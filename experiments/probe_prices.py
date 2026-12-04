"""Does the model's price move the way a person would expect?

For the most listed models, one detail at a time is changed (mileage, model year,
condition, title status) while the others stay fixed, and every step in the
"wrong" direction is counted.

Run from the repo root:  ``python experiments/probe_prices.py``
Writes ``reports/price_probe.csv`` (one row per wrong step).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.main.compatibility import CASCADE, load_compatibility  # noqa: E402
from src.main.predict import load_metadata, load_model, predict_price  # noqa: E402

TOP_MODELS = 60
MILEAGES = [10_000, 30_000, 60_000, 90_000, 120_000, 150_000, 200_000]
# worst to best, as a buyer would rank them
CONDITIONS = ["salvage", "fair", "good", "excellent", "like new", "new"]
TITLES = ["salvage", "rebuilt", "clean"]
SMALL = 0.01  # ignore wiggles under 1 %


def top_cars(compat) -> list[dict]:
    """The most listed models, each with its most common details."""
    pairs = [(info["n"], make, model) for make, m in compat.meta["makes"].items()
             if make != "unknown" for model, info in m["models"].items()]
    cars = []
    for _, make, model in sorted(pairs, reverse=True)[:TOP_MODELS]:
        lo, hi = compat.year_range(make, model)
        year = int(np.clip(2015, lo, hi))
        chosen: dict[str, str] = {}
        for field in CASCADE:
            chosen[field] = compat.options(make, model, chosen, field, year)[0]
        cars.append({"make": compat.label(make), "model": compat.label(make, model),
                     "year": year, "mileage": 90_000, "condition": "good",
                     "title_status": "clean", "_years": range(max(lo, 2000), min(hi, 2023) + 1),
                     **chosen})
    return cars


def sweep(car: dict, column: str, values: list, model, meta) -> np.ndarray:
    """Predicted price of ``car`` with ``column`` set to each of ``values``."""
    rows = [{**{k: v for k, v in car.items() if k != "_years"}, column: value}
            for value in values]
    return predict_price(rows, model, meta).price


def run_probe(model, meta) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every sweep; returns ``(summary_per_detail, wrong_steps)``."""
    compat = load_compatibility()
    known_cond = set(meta["input_schema"]["categories"]["condition"])
    known_title = set(meta["input_schema"]["categories"]["title_status"])
    wrong, summary = [], []
    cars = top_cars(compat)
    # column -> (values, +1 if price should rise along them, -1 if it should fall)
    sweeps = {"mileage": (lambda c: MILEAGES, -1), "year": (lambda c: list(c["_years"]), 1),
              "condition": (lambda c: [v for v in CONDITIONS if v in known_cond], 1),
              "title_status": (lambda c: [v for v in TITLES if v in known_title], 1)}
    for column, (values_of, direction) in sweeps.items():
        steps = bad_steps = ends = bad_ends = 0
        sizes = []
        for car in cars:
            values = values_of(car)
            if len(values) < 2:
                continue
            price = sweep(car, column, values, model, meta)
            change = direction * np.diff(price) / price[:-1]
            steps += len(change)
            for i in np.flatnonzero(change < -SMALL):
                bad_steps += 1
                sizes.append(-change[i])
                wrong.append({"column": column, "make": car["make"], "model": car["model"],
                              "from": values[i], "to": values[i + 1],
                              "price_from": round(float(price[i])),
                              "price_to": round(float(price[i + 1]))})
            ends += 1
            bad_ends += bool(direction * (price[-1] - price[0]) < 0)
        summary.append({"detail": column, "steps": steps, "wrong_steps": bad_steps,
                        "wrong_share": bad_steps / max(steps, 1),
                        "median_size": float(np.median(sizes)) if sizes else 0.0,
                        "max_size": float(max(sizes, default=0)),
                        "cars_wrong_end_to_end": bad_ends, "cars": ends})
    return pd.DataFrame(summary), pd.DataFrame(wrong)


def main() -> None:
    """Probe the production model, print a summary and save the wrong steps."""
    summary, wrong = run_probe(load_model(), load_metadata())
    (ROOT / "reports").mkdir(exist_ok=True)
    wrong.to_csv(ROOT / "reports" / "price_probe.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if len(wrong):
        wrong = wrong.assign(size=(wrong.price_to - wrong.price_from).abs() / wrong.price_from)
        for column, group in wrong.groupby("column"):
            print(f"\nlargest {column} surprises:")
            print(group.nlargest(4, "size").to_string(index=False))


if __name__ == "__main__":
    main()
