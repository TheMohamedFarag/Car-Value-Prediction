"""Input validation and prediction robustness (runs on a small CPU model)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.main.predict import predict_price, validate_input
from src.main.robustness import (BASE_CAR, boundary_cases, malformed_cases,
                                 missing_value_cases, unseen_category_cases)


def _ok(prices: np.ndarray, n: int) -> None:
    assert len(prices) == n
    assert np.all(np.isfinite(prices)) and np.all(prices >= 0)


def test_validate_fills_missing_columns(small_model: Any) -> None:
    _, meta = small_model
    clean, warns = validate_input({"make": "Ford", "year": "2012"}, meta)
    assert list(clean.columns)[:2] == ["make", "model"]
    assert clean.loc[0, "make"] == "ford" and clean.loc[0, "year"] == 2012
    assert clean.loc[0, "model"] == "unknown"
    assert any("Missing columns" in w for w in warns)


def test_validate_parses_and_clips_numbers(small_model: Any) -> None:
    _, meta = small_model
    clean, warns = validate_input([{**BASE_CAR, "mileage": "85,000"},
                                   {**BASE_CAR, "mileage": -10},
                                   {**BASE_CAR, "mileage": "abc"}], meta)
    assert clean["mileage"].tolist()[:2] == [85000, 0]
    assert clean["mileage"].dtype == np.int64
    assert any("invalid" in w for w in warns) and any("clipped" in w for w in warns)


def test_aliases_and_electric_rules(small_model: Any) -> None:
    _, meta = small_model
    clean, _ = validate_input([{**BASE_CAR, "make": "Chevy", "model": "Silverado 1500 4WD"},
                               {**BASE_CAR, "make": "ford", "model": "F 150"},
                               {**BASE_CAR, "fuel": "Electric", "cylinders": None}], meta)
    assert clean["make"].tolist()[0] == "chevrolet"
    assert clean["model"].tolist()[:2] == ["silverado 1500", "f150"]
    assert clean["cylinders"].tolist()[2] == "none"


def test_out_of_training_range_warns(small_model: Any) -> None:
    _, meta = small_model
    _, warns = validate_input({**BASE_CAR, "year": 1960}, meta)
    assert any("training range" in w for w in warns)


def test_empty_input_rejected(small_model: Any) -> None:
    _, meta = small_model
    with pytest.raises(ValueError):
        validate_input(pd.DataFrame(), meta)


@pytest.mark.parametrize("cases", [boundary_cases, unseen_category_cases,
                                   missing_value_cases, malformed_cases])
def test_scenarios_never_crash(small_model: Any, cases: Any) -> None:
    model, meta = small_model
    rows = cases()
    _ok(predict_price(rows, model, meta).price, len(rows))


def test_standard_split_reasonable(small_model: Any, split: dict[str, Any]) -> None:
    model, meta = small_model
    from src.main.evaluation import regression_metrics

    r = predict_price(split["X_test"].head(1000), model, meta)
    assert regression_metrics(split["y_test"].head(1000), r.price)["r2"] > 0.3


def test_batch_equals_single(small_model: Any, split: dict[str, Any]) -> None:
    model, meta = small_model
    sub = split["X_test"].head(20)
    batch = predict_price(sub, model, meta).price
    single = [predict_price(sub.iloc[[i]], model, meta).price[0] for i in range(len(sub))]
    np.testing.assert_allclose(batch, single, atol=1.0)


def test_interval_brackets_price(small_model: Any) -> None:
    model, meta = small_model
    r = predict_price(BASE_CAR, model, meta)
    assert r.low[0] <= r.price[0] <= r.high[0]


def test_real_model_robustness_report(real_model: Any) -> None:
    """Integration: the exported best_model.pkl passes every robustness scenario."""
    from src.main.robustness import run_robustness

    model, meta = real_model
    report = run_robustness(model, meta, n_standard=500, save=False)
    failed = report[~report["passed"]]
    assert failed.empty, failed.to_string()
