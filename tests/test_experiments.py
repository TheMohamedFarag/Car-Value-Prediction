"""Winner-selection rule of the benchmark (skipped without experiment dependencies)."""
from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip("optuna")
pytest.importorskip("threadpoolctl")

from experiments.confirm import select  # noqa: E402


def _table(r2: list[float], rmse: list[float]) -> pd.DataFrame:
    n = len(r2)
    return pd.DataFrame({"algorithm": list("abc")[:n], "r2_mean": r2, "rmse_mean": rmse,
                         "mae_mean": rmse, "r2_std": [0.01] * n, "r2_gap": [0.1] * n,
                         "latency_1_ms": [50.0] * n, "latency_1000_ms": [90.0] * n,
                         "model_size_mb": [10.0] * n, "fit_s_mean": [5.0] * n})


def test_clear_leader_wins() -> None:
    name, reason = select(_table([0.86, 0.80, 0.70], [5000.0, 6000.0, 7000.0]))
    assert name == "a" and "no other model" in reason


def test_tie_broken_by_error() -> None:
    name, _ = select(_table([0.860, 0.858, 0.70], [5400.0, 5300.0, 7000.0]))
    assert name == "b"
