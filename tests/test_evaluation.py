"""Metric and bootstrap correctness."""
from __future__ import annotations

import numpy as np
import pytest

from src.main.evaluation import bootstrap_metrics, regression_metrics, summarize_trials


def test_perfect_predictions() -> None:
    y = np.array([1000.0, 5000.0, 20000.0])
    m = regression_metrics(y, y)
    assert m["mae"] == 0 and m["rmse"] == 0 and m["r2"] == 1.0


def test_known_values() -> None:
    m = regression_metrics([10_000, 20_000], [11_000, 18_000])
    assert m["mae"] == pytest.approx(1500)
    assert m["rmse"] == pytest.approx(np.sqrt((1e6 + 4e6) / 2))


def test_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        regression_metrics([1, 2, 3], [1, 2])


def test_bootstrap_ci_contains_point_estimate() -> None:
    rng = np.random.default_rng(1)
    y = rng.uniform(1000, 50000, 2000)
    p = y + rng.normal(0, 3000, 2000)
    s = summarize_trials(bootstrap_metrics(y, p, n_trials=100))
    r2 = regression_metrics(y, p)["r2"]
    assert s["r2"]["ci_low"] <= r2 <= s["r2"]["ci_high"]
