"""Robustness checks for the final pipeline across input scenarios.

Scenarios: standard test rows, boundary/extreme specs, unseen categories,
missing values, malformed types, missing columns, batch-vs-single consistency
and determinism. Each check returns pass/fail plus details; the report goes to
``paths.robustness_csv``.

Run from the repo root:  ``python -m src.main.robustness``
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from src.conf.config import get_config, resolve_path
from src.main.evaluation import regression_metrics
from src.main.predict import load_metadata, load_model, predict_price
from src.utils.io import load_split
from src.utils.logger import get_logger

log = get_logger(__name__)

BASE_CAR: dict[str, Any] = {"make": "toyota", "model": "camry", "year": 2015,
                            "mileage": 90000, "condition": "good", "cylinders": "4 cylinders",
                            "fuel": "gas", "title_status": "clean",
                            "transmission": "automatic", "drive": "fwd", "type": "sedan"}


def _valid(prices: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(prices)) and np.all(prices >= 0))


def _variants(**overrides: list[Any]) -> list[dict[str, Any]]:
    rows = []
    for col, values in overrides.items():
        rows += [{**BASE_CAR, col: v} for v in values]
    return rows


def boundary_cases() -> list[dict[str, Any]]:
    """Extreme but legal specs: oldest/newest years, zero and huge mileage."""
    d = get_config()["data"]["valid_ranges"]
    return _variants(year=[d["year"][0], 1960, 1995, 2026, d["year"][1]],
                     mileage=[0, 1, 5, 300000, 999999, d["mileage"][1]])


def unseen_category_cases() -> list[dict[str, Any]]:
    """Category values that never appeared in training."""
    return _variants(make=["zzz_motors"], model=["hypercar x9000"], fuel=["hydrogen"],
                     type=["spaceship"], condition=["mint"], drive=["6wd"])


def missing_value_cases() -> list[dict[str, Any]]:
    """Blank / None / NaN values in every column."""
    rows = []
    for c in BASE_CAR:
        rows += [{**BASE_CAR, c: None}, {**BASE_CAR, c: ""}, {**BASE_CAR, c: np.nan}]
    rows.append({c: None for c in BASE_CAR})
    return rows


def malformed_cases() -> list[dict[str, Any]]:
    """Wrong types: text in numeric fields, negative / infinite numbers, numbers as text."""
    return _variants(mileage=["abc", "85,000", "-500", float("inf"), " 12000 ", True],
                     year=["two thousand", "2015.0", 3000, -1, 1800],
                     make=[123, "  TOYOTA  "], cylinders=[6])


def _check(name: str, fn: Callable[[], tuple[bool, str, int]]) -> dict[str, Any]:
    try:
        passed, detail, n = fn()
    except Exception as exc:  # a crash is a failed robustness check
        passed, detail, n = False, f"raised {type(exc).__name__}: {exc}", 0
    log.info("[%s] %s -> %s", "PASS" if passed else "FAIL", name, detail)
    return {"scenario": name, "passed": passed, "n_rows": n, "detail": detail}


def run_robustness(model: BaseEstimator | None = None, metadata: dict[str, Any] | None = None,
                   n_standard: int = 2000, save: bool = True) -> pd.DataFrame:
    """Run every scenario and return a pass/fail report.

    Args:
        model: Fitted model (default: ``load_model()``).
        metadata: Model metadata (default: ``load_metadata()``).
        n_standard: Test rows used for the standard / consistency checks.
        save: Write the report to ``paths.robustness_csv``.

    Returns:
        DataFrame with ``scenario, passed, n_rows, detail``.
    """
    model = model or load_model()
    meta = metadata or load_metadata()
    data = load_split()
    Xs = data["X_test"].head(n_standard)
    ys = data["y_test"].head(n_standard)

    def standard() -> tuple[bool, str, int]:
        r = predict_price(Xs, model, meta)
        m = regression_metrics(ys, r.price)
        return _valid(r.price) and m["r2"] > 0.5, f"R2={m['r2']:.3f} MAE=${m['mae']:,.0f}", len(Xs)

    def scenario(rows_fn: Callable[[], list[dict[str, Any]]]) -> Callable[[], tuple[bool, str, int]]:
        def run() -> tuple[bool, str, int]:
            rows = rows_fn()
            r = predict_price(rows, model, meta)
            ok = _valid(r.price) and len(r.price) == len(rows)
            return ok, (f"{len(rows)} rows, price ${r.price.min():,.0f}-${r.price.max():,.0f}, "
                        f"{len(r.warnings)} warning(s)"), len(rows)
        return run

    def missing_columns() -> tuple[bool, str, int]:
        r = predict_price({"make": "ford", "year": 2012}, model, meta)
        return _valid(r.price) and len(r.warnings) > 0, f"price ${r.price[0]:,.0f}", 1

    def batch_vs_single() -> tuple[bool, str, int]:
        sub = Xs.head(50)
        batch = predict_price(sub, model, meta).price
        single = np.array([predict_price(sub.iloc[[i]], model, meta).price[0]
                           for i in range(len(sub))])
        diff = float(np.max(np.abs(batch - single)))
        return diff < 1.0, f"max |batch - single| = ${diff:.4f}", len(sub)

    def row_order() -> tuple[bool, str, int]:
        sub = Xs.head(200)
        a = predict_price(sub, model, meta).price
        b = predict_price(sub.iloc[::-1], model, meta).price[::-1]
        diff = float(np.max(np.abs(a - b)))
        return diff < 1.0, f"max diff after reversing rows = ${diff:.4f}", len(sub)

    def determinism() -> tuple[bool, str, int]:
        a = predict_price(Xs, model, meta).price
        b = predict_price(Xs, model, meta).price
        return bool(np.array_equal(a, b)), "two identical calls give identical output", len(Xs)

    def empty_input() -> tuple[bool, str, int]:
        try:
            predict_price(pd.DataFrame(), model, meta)
        except ValueError as exc:
            return True, f"rejected cleanly: {exc}", 0
        return False, "empty input was not rejected", 0

    def mileage_trend() -> tuple[bool, str, int]:  # soft sanity check
        rows = [{**BASE_CAR, "mileage": m} for m in (10000, 60000, 120000, 200000)]
        p = predict_price(rows, model, meta).price
        return bool(p[0] >= p[-1]), "price at 10k mi >= price at 200k mi: " + \
            ", ".join(f"${v:,.0f}" for v in p), len(rows)

    checks = [("standard_test_rows", standard),
              ("boundary_extreme_specs", scenario(boundary_cases)),
              ("unseen_categories", scenario(unseen_category_cases)),
              ("missing_values", scenario(missing_value_cases)),
              ("malformed_types", scenario(malformed_cases)),
              ("missing_columns", missing_columns),
              ("empty_input_rejected", empty_input),
              ("batch_equals_single", batch_vs_single),
              ("row_order_invariance", row_order),
              ("determinism", determinism),
              ("mileage_sanity_trend", mileage_trend)]
    report = pd.DataFrame([_check(n, f) for n, f in checks])
    log.info("Robustness: %d/%d checks passed", int(report["passed"].sum()), len(report))
    if save:
        path = resolve_path("robustness_csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        report.to_csv(path, index=False)
        log.info("Saved %s", path)
    return report


if __name__ == "__main__":
    log.info("\n%s", run_robustness().to_string(index=False))
