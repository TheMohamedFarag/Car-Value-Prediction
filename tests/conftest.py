"""Shared fixtures.

``small_model`` fits a cut-down copy of the production pipeline on 3,000 training
rows, so most tests do not depend on a finished training run.
``real_model`` uses the exported ``best_model.pkl`` and is skipped if it is absent.
"""
from __future__ import annotations

from typing import Any

import pytest

from src.conf.config import resolve_path


@pytest.fixture(scope="session")
def split() -> dict[str, Any]:
    if not resolve_path("split_data").exists():
        pytest.skip("src/resources/data/split_data.pkl not present")
    from src.utils.io import load_split

    return load_split()


@pytest.fixture(scope="session")
def small_model(split: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    from src.main.model import build_input_schema, build_pipeline

    X, y = split["X_train"].head(3000), split["y_train"].head(3000)
    pipe = build_pipeline(overrides={"n_estimators": 60, "learning_rate": 0.1}).fit(X, y)
    meta = {"model": "xgboost", "input_schema": build_input_schema(X),
            "prediction_interval": {"low_q": 0.1, "high_q": 0.9,
                                    "low_ratio": 0.7, "high_ratio": 1.3}}
    return pipe, meta


@pytest.fixture(scope="session")
def real_model() -> tuple[Any, dict[str, Any]]:
    if not resolve_path("best_model").exists():
        pytest.skip("best_model.pkl not trained yet")
    from src.main.predict import load_metadata, load_model

    return load_model(), load_metadata()
